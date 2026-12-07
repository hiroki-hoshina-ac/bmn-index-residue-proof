"""Short-root vacuum periods, transverse variable at zero, U(3) degree five."""
from collections import Counter, defaultdict
from functools import lru_cache

from kkkl_cross_flag_walls import fingerprint
from kkkl_degree_four_certificate import cluster_rows
from kkkl_fifth_partial_periods import MASS, ROT, exponents
from kkkl_first_face_factorization import Binomials
from kkkl_partial_flux_faces import perturb

PRIMES = (2, 7, 19)


@lru_cache(None)
def pole_jet(factors, p):
    """Logarithmic residue at p; keep shape-only factors outside the jet."""
    regular = dict(factors)
    order = -regular.pop(p)
    assert order in (1, 2)
    base = Binomials(PRIMES)
    for r, n in regular.items():
        base.binomial(p/r, n)
    if order == 1:
        return {base.signature(): -1}
    # dz/z=dh/(1+h), z=p(1+h); the double pole contributes the derivative.
    terms = Counter({base.signature(): -1})
    for r, n in regular.items():
        x = p/r
        term = Binomials(PRIMES, base.signature())
        for j, v in enumerate(exponents(x)):
            term.mono[j] += v
        term.binomial(x, -1)
        terms[term.signature()] -= n
    return terms


def columns():
    near = perturb(ROT, MASS)[2]
    out = defaultdict(Counter)
    for rows in cluster_rows(ROT, MASS, 5, (2, 0, -2)):
        shapes = tuple(row[3] for row in rows)
        (sg, mono, bins), _ = fingerprint(ROT, MASS, shapes, {}, {}, {}, 1, 1)
        for axis in (0, 1):
            f = near.copy()
            for row in rows:
                f.update(row[1][axis])
            factors = tuple(sorted((r, n) for r, n in f.items() if n))
            for p, n in factors:
                if n >= 0:
                    continue
                dst = out[axis, exponents(p)]
                for (sign, shift, more), weight in pole_jet(factors, p).items():
                    powers = Counter(dict(bins))
                    powers.update(dict(more))
                    e = tuple(a+b for a,b in zip(mono,shift))
                    dst[1, e, tuple(sorted((r,k) for r,k in powers.items() if k))] += sg*sign*weight
    return {key: {sig:w for sig,w in col.items() if w} for key,col in out.items()}


def check_residue_sum(boundary):
    """Use endpoint residues of the original one-variable forms at two other points."""
    from fractions import Fraction as Q
    from kkkl_complete_vacuum_faces import residue_at_infinity
    from kkkl_fifth_partial_span import evaluate

    prime = 1000000007
    axis_columns = [Counter(), Counter()]
    for (axis, _), terms in boundary.items():
        axis_columns[axis].update(terms)
    for a, b, m in ((3, 5, 23), (5, 11, 31)):
        rot, mass = (Q(a), Q(b), Q(1,a*b)), Q(m)
        near = perturb(rot, mass)[2]
        endpoint = [Q(0), Q(0)]
        for rows in cluster_rows(rot, mass, 5, (2,0,-2)):
            scale = rows[0][0]*rows[1][0]*rows[2][0]
            for axis in (0,1):
                roots = near.copy()
                for row in rows:
                    roots.update(row[1][axis])
                endpoint[axis] += scale*(1+residue_at_infinity(roots))
        found, = evaluate(axis_columns, prime, [(a,b,m)])
        assert all((int(x)*r.denominator+r.numerator) % prime == 0
                   for x, r in zip(found, endpoint))
        print('residue sum checked against origin and infinity:', a, b, m, flush=True)


def main():
    from itertools import permutations
    from pathlib import Path
    from random import Random
    from subprocess import run
    from tempfile import TemporaryDirectory

    import numpy as np

    from kkkl_binomial_identity import emit
    from kkkl_fifth_companion_periods import companion_columns
    from kkkl_fifth_partial_span import evaluate, row_reduce
    from kkkl_unrefined_charge_reconstruction import orbits

    old = companion_columns()
    boundary = columns()
    assert len(boundary) == 182
    check_residue_sum(boundary)
    ordered = [boundary[k] for k in sorted(boundary)]
    allowed = sorted({(a-c,b-c,h) for h,t in orbits(5) for a,b,c in permutations(t)})
    physical = [{(1, e, ()): 1} for e in allowed]
    for prime, seed in ((998244353, 867), (1000000007, 2521)):
        rng = Random(seed)
        pts = [tuple(rng.randrange(2, prime) for _ in range(3)) for _ in range(450)]
        matrix = evaluate(old+ordered+physical, prime, pts)
        piv, reduced = row_reduce(matrix, prime)
        assert len(piv) == 379 and piv[-195:] == list(range(640,835))
        assert sum(j < 458 for j in piv) == 150
        print(prime, 'rank 184, with 195 physical monomials rank 379', flush=True)
        if prime != 998244353:
            continue
        tests, counts, common = set(), Counter(), set()
        for j in range(458,640):
            if j in piv:
                continue
            rows = np.flatnonzero(reduced[:,j])
            diff = Counter()
            parts = [(1, ordered[j-458])]
            if len(rows):
                i, = rows
                k = piv[i]
                assert reduced[i,j] == 1 and (k <= 24 or k >= 458)
                parts.append((-1, old[k] if k <= 24 else ordered[k-458]))
                counts['mixed' if k < 24 else 'old face' if k == 24 else 'new face'] += 1
                if k < 24:
                    common.add(k)
            else:
                counts['zero'] += 1
            for scale, col in parts:
                for (sg, e, fs), w in col.items():
                    diff[1,e,fs] += scale*sg*w
            terms = frozenset((k,w) for k,w in diff.items() if w)
            if terms:
                tests.add(terms)
        assert counts == {'zero':60, 'mixed':48, 'old face':6, 'new face':34}
        assert len(common) == 21 and len(tests) == 6
        with TemporaryDirectory() as temp:
            path = Path(temp)/'vacuum.dat'
            with path.open('w') as out:
                for t in tests:
                    emit(dict(t), out)
            binary = Path(temp)/'verify'
            run(['g++','-O3',Path(__file__).with_name('kkkl_binomial_zero.cc'),
                 '-lgmpxx','-lgmp','-o',binary], check=True)
            with path.open() as src:
                result = run([binary], stdin=src, text=True, capture_output=True, check=True)
            assert len(result.stdout.splitlines()) == 6
        print(dict(counts), '21 shared mixed directions; all 148 equalities exact', flush=True)


if __name__ == '__main__':
    main()
