"""Degree four: partial flux and both orders at all one-box finite intersections."""
from fractions import Fraction as Q
from math import prod
from kkkl_all_rotation_periods import inventory
from kkkl_mixed_period_relations import ordered_period_products, evaluate
from kkkl_moving_faces import tag
from kkkl_joint_flux_walls import wall_matrix, reduce, P
from kkkl_partial_rotation_walls import linear_combination, expand


def columns():
    primes = (2, 7, 19)
    rot = (Q(2), Q(7), Q(1, 14))
    data = inventory(rot, Q(19), 1, partial=True, include_mass=True)
    assert len(data) == 72 and sum(any(v) for v in data.values()) == 51
    labels = {point: point for point in data}
    params = (Q(3), Q(5), Q(23))
    independent = inventory((Q(3), Q(5), Q(1, 15)), Q(23), 1,
                            partial=True, include_mass=True)
    unique = {}
    for axis in (0, 1):
        rows, _ = ordered_period_products(rot, Q(19), labels, axis=axis, partial=True, degree=1)
        for point, terms in rows.items():
            image = tuple(prod(v**e for v, e in zip(params, tag(x, primes))) for x in point)
            assert evaluate(terms, params) == independent[image][axis]
            key = tuple(sorted((s, w) for s, w in terms.items() if w))
            if key:
                unique.setdefault(key, dict(key))
    assert len(unique) == 21
    return list(unique.values())


if __name__ == '__main__':
    cols = columns()
    labels, rows = wall_matrix(cols)
    pivots, kernel = reduce(rows)
    assert (len(labels), len(pivots), len(kernel)) == (60, 18, 3)
    # The coordinates in the three free columns are a unit matrix and survive
    # lifting. Exact polynomial division proves regularity over Q for each lift.
    tops = []
    for vector in kernel:
        lifted = [x if x < P//2 else x-P for x in vector]
        poly = expand(linear_combination(cols, lifted))
        if poly:
            tops.append(max(h for i, j, h in poly))
    assert sorted(tops) == [10, 13]
    print('72 centers; 51 nonzero; 21 columns; pole rank 18; Laurent image tops 10,13')
