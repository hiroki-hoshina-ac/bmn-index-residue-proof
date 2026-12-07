"""Exact rank lower bound for intersection with the bounded physical charge space."""
from itertools import combinations_with_replacement, permutations
from math import prod
from random import Random
from kkkl_joint_flux_walls import P, mod, reduce
from kkkl_degree_four_double_periods import columns
from kkkl_degree_four_projection import columns as trial_faces
from kkkl_trace_face_trial import Expr, node, nodes


def physical_orbits():
    result = []
    for h in range(-2, 5):
        total = 4-h
        pair_min = 2*max(0, -h)
        # Every coordinate is <= total-pair_min. The other two upper
        # bounds then give a lower bound of 2*pair_min-total.
        limits = range(2*pair_min-total, total-pair_min+1)
        for triple in combinations_with_replacement(limits, 3):
            if sum(triple) == total and triple[0]+triple[1] >= pair_min:
                result.append((h, sorted(set(permutations(triple)))))
    assert len(result) == 29
    return result


def face_graph():
    a, b, m = [Expr(v, node('v', j, 0)) for j, v in enumerate((2, 7, 19))]
    _, v, p = trial_faces((a, b, 1/(a*b)), m)
    live = {v.i, p.i}
    for idx in reversed(range(len(nodes))):
        op, i, j = nodes[idx]
        if idx in live and op not in ('v', 'c'):
            live.update((i, j))
    return [(idx, *nodes[idx]) for idx in sorted(live)], (v.i, p.i)


def eval_graph(graph, angles, prime=P):
    ops, indices = graph
    values = {}
    for idx, op, i, j in ops:
        if op == 'v': value = angles[i]
        elif op == 'c': value = i * pow(j, -1, prime)
        elif op == '+': value = values[i]+values[j]
        elif op == '-': value = values[i]-values[j]
        elif op == '*': value = values[i]*values[j]
        elif op == '/': value = values[i]*pow(values[j], -1, prime)
        else: raise ValueError(op)
        values[idx] = value % prime
    return [values[i] for i in indices]


def sample(cols, count):
    from functools import lru_cache
    graph = face_graph()
    physical = physical_orbits()
    rng = Random(20261206)
    rows = []
    while len(rows) < count:
        a, b, m = angles = [rng.randrange(2, P-1) for _ in range(3)]
        s = (a, b, pow(a*b, -1, P))
        @lru_cache(None)
        def mon(k):
            return prod(pow(v, n, P) for v, n in zip(angles, k)) % P
        @lru_cache(None)
        def term(sig):
            sign, mono, factors = sig
            return mod(sign)*mon(mono)*prod(pow((1-mon(k)) % P, n, P) for k,n in factors) % P
        try:
            row = [sum(mod(w)*term(sig) for sig,w in c.items() if w) % P for c in cols]
            row.extend(eval_graph(graph, angles))
        except ValueError as exc:
            if 'invertible' not in str(exc): raise
            continue
        row.extend(pow(m,h,P)*sum(prod(pow(si,p,P) for si,p in zip(s,u)) for u in orbit) % P
                   for h, orbit in physical)
        rows.append(row)
    return rows


if __name__ == '__main__':
    from kkkl_mixed_wall_columns import build
    from kkkl_partial_rotation_walls import linear_combination, expand
    cols = columns()+list(build(3).values())
    data = sample(cols, 95)
    size = len(cols)+2
    pivots, kernel = reduce([row[:size] for row in data])
    assert size == 38 and len(pivots) == 37 and len(kernel) == 1
    lifted = [x if x < P//2 else x-P for x in kernel[0]]
    assert lifted[-2:] == [0, 0]
    assert not expand(linear_combination(cols, lifted[:-2]))
    # One independent exact relation gives the upper bound of 37 in
    # characteristic zero. All 29 physical characters add independent rows
    # in the transposed matrix modulo P, hence also over Q.
    combined_rank = len(reduce(data)[0])
    assert combined_rank == 37+29
    print('38 columns; nuisance rank 37; 29 physical characters; combined rank 66')
