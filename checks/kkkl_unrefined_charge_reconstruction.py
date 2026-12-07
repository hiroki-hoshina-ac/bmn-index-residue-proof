"""U(3) charge reconstruction using the KKKL diagonal and lower degrees."""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, permutations

import sympy as sp


def orbits(degree):
    for h in range(-(degree//2), degree+1):
        total = degree-h
        pair_min = 2*max(0, -h)
        high = total-pair_min
        for triple in combinations_with_replacement(range(total-2*high, high+1), 3):
            if sum(triple) == total and sum(triple[:2]) >= pair_min:
                yield h, triple


def lower_coefficient(degree, h, triple):
    # KKKL (3.51), (3.78), with the vacuum prefactor removed.
    a, b, c = triple
    weight = (a-c, b-c)
    if (degree, h) == (2, 2):
        return 2*int(weight == (0, 0))
    if (degree, h) == (3, 1):
        return {(2, 0):1, (0, 2):1, (-2, -2):1,
                (-1, 0):-1, (0, -1):-1, (1, 1):-1}.get(weight, 0)
    if (degree, h) == (3, 2):
        return 2*int(weight in ((1, 0), (0, 1), (-1, -1)))
    raise ValueError((degree, h))


def system(maximum):
    keys = [(d, h, u) for d in range(4, maximum+1) for h, u in orbits(d)]
    index = {key:i for i, key in enumerate(keys)}
    rows = defaultdict(Counter)
    rhs = Counter()
    for i, (d, h, triple) in enumerate(keys):
        for a, b, c in set(permutations(triple)):
            rows['slice', d, a-c-h, b-c-h][i] += 1
        if h < 0:
            row = ('reflection', i)
            source = (d+h, -h, tuple(v+h for v in triple))
            rows[row][i] = 1
            if source in index:
                rows[row][index[source]] = -1
            else:
                rhs[row] = lower_coefficient(*source)
    for d in range(4, maximum+1):
        rhs['slice', d, -d, -d] = {4:12, 5:21}[d]
    labels = sorted(rows)
    assert set(rhs) <= set(labels)
    return (keys, sp.Matrix([[rows[k][j] for j in range(len(keys))] for k in labels]),
            sp.Matrix([rhs[k] for k in labels]))


def coefficient(keys, values, key):
    return values[keys.index(key)]


def twisted_edge():
    # HNO (4.20), geometric expansion only to x^4 and first order in p.
    half = [1, 0, 0, 0, 0]
    for k in range(1, 4):
        for j in range(k, 5):
            half[j] += half[j-k]
    return half[4], sum(half[3-k] for k in range(1, 4))


def main():
    A = (4, 4, (0, 0, 0))
    B = (4, 3, (0, 0, 1))
    C = (4, 1, (1, 1, 1))
    for maximum in (4, 5):
        keys, matrix, rhs = system(maximum)
        rank = matrix.rank()
        assert rank == matrix.row_join(rhs).rank()
        assert (len(keys), rank) == {4:(29, 26), 5:(76, 66)}[maximum]
        solution, = sp.linsolve((matrix, rhs))
        get = lambda key: coefficient(keys, solution, key)
        assert sp.expand(get(C)-3*get(B)-2*get(A)) == -23
        if maximum == 5:
            assert sp.expand(get((5, -1, (2, 2, 2)))-get(C)) == 0
            assert get((5, -2, (2, 2, 3))) == 2
        print(maximum, 'columns, rank, nullity:', len(keys), rank, len(keys)-rank)
    a, b = twisted_edge()
    total = 3*b+2*a-23
    assert (a, b, total) == (4, 4, -3)
    from kkk_lens_origin_d5 import origin
    vacuum = origin()
    assert (total-vacuum[5, 2, 2, 2], 2-vacuum[5, 2, 2, 3]) == (21, -7)
    print('A, B, C:', a, b, total, 'and vacuum-subtracted coefficients: +21, -7')


if __name__ == '__main__':
    main()
