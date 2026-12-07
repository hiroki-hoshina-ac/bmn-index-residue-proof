"""All finite second poles following a D.1-admitted adjacent vacuum pole, d=5.

Pole locations are monomials in s1,s2,m, evaluated at three distinct primes.
This injectively tags exponent vectors. Laurent products for the rotation-only
poles are also compared before numerical specialization. No BM table is read.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod

from kkkl_cross_flag_walls import patch_rows, fingerprint
from kkkl_flag_inventory import long_measure
from kkkl_partial_flux_faces import normalized_value, perturb


def first_faces(rot, mass):
    tables = [[list(patch_rows(rot, mass, i, d, (2, 0, -2))) for d in range(6)]
              for i in range(3)]
    near = perturb(rot, mass)[2]
    distant = long_measure(rot, mass)
    for a in range(6):
        for b in range(6-a):
            for terms in product(tables[0][a], tables[1][b], tables[2][5-a-b]):
                for i, (_, _, weights, _) in enumerate(terms):
                    for axis in (0, 1):
                        for p, angle in weights[axis].items():
                            assert p == rot[i]**-4 and angle == Q(1, 3)
                            factors = [near.copy(), near.copy(), distant.copy()]
                            for _, fs, _, _ in terms:
                                for dst, src in zip(factors, fs):
                                    dst.update(src)
                            first, second, long = factors[axis], factors[1-axis], factors[2]
                            assert first.pop(p) == -1
                            yield (axis, i, p, first, second, long, tuple(t[3] for t in terms),
                                   prod(t[0] for t in terms))


def residue_at_infinity(factors):
    """Residue of prod(1-w/r)^e dw/w at infinity from its Laurent series."""
    degree = sum(factors.values())
    if degree < 0:
        return Q(0)
    lead = prod((-1/r)**e for r,e in factors.items() if e)
    # In t=1/w the product is lead*t^(-degree)*prod(1-r*t)^e.
    jet = [Q(1)]+[Q(0)]*degree
    for r,e in factors.items():
        for _ in range(abs(e)):
            if e > 0:
                for j in range(degree,0,-1):
                    jet[j] -= r*jet[j-1]
            else:
                for j in range(1,degree+1):
                    jet[j] += r*jet[j-1]
    return -lead*jet[degree]


def rotational_names(rot, patch, x):
    names = []
    for j in range(3):
        if j == patch:
            continue
        k = 3 - patch - j
        # A group (i,j) has one pair of flags on each of the three first patches.
        for name, center, group in (
            ('A', rot[patch]**4*rot[j]**7, (patch,j)),
            ('B', rot[patch]**9*rot[j]**2, (j,patch)),
            ('C', rot[j]**5, (k,j)),
        ):
            if x == center:
                names.append((group,name))
    assert len(names) == 1
    return names[0]


def audit(a, b, mass):
    a,b,mass = map(Q,(a,b,mass))
    rot = (a,b,1/(a*b))
    groups = defaultdict(list)
    locations = defaultdict(Counter)
    successes = Counter()
    for axis,i,p,first,second,long,shapes,scale in first_faces(rot,mass):
        pref = -scale*normalized_value(first,p)
        restricted = second.copy()
        for r,e in long.items():
            restricted[r/p] += e
        finite = Q(0)
        successes['first'] += 1
        for x,e in restricted.items():
            if e >= 0:
                continue
            assert e == -1
            amplitude = -pref*prod((1-x/r)**n for r,n in restricted.items() if n and r!=x)
            finite += amplitude
            successes['second'] += 1
            locations[axis,i][x] += amplitude
            if x.numerator % int(mass) == 0 or x.denominator % int(mass) == 0:
                continue
            group,name = rotational_names(rot,i,x)
            short0, long0 = second.copy(), long.copy()
            powers = (short0.get(x,0), long0.get(p*x,0))
            assert sorted(powers)==[-1,0]
            if powers[0] == -1:
                del short0[x]
            else:
                del long0[p*x]
            sig, value = fingerprint(rot,mass,shapes,first,short0,long0,p,p*x)
            assert value == amplitude
            groups[group].append((axis,name,sig,powers))
        assert pref + finite + pref*residue_at_infinity(restricted) == 0
    assert successes == {'first':54, 'second':612}
    assert all(len(col)==18 and all(col.values()) for col in locations.values())
    assert all(locations[0,i] == locations[1,i] for i in range(3))
    assert len(groups)==6
    for (i,j),flags in sorted(groups.items()):
        assert sorted((axis,name) for axis,name,_,_ in flags)==list(product((0,1),'ABC'))
        assert len({sig for _,_,sig,_ in flags})==1
    assert len({flags[0][2] for flags in groups.values()})==6
    tag = ((1,0),(0,1),(-1,-1))
    for (i,j) in groups:
        mass_exp = tuple(x+9*y for x,y in zip(tag[i],tag[j]))
        for pair,flags in groups.items():
            exponent = sum(n for (u,v,k),n in flags[0][2][2]
                           if k and (u+k*mass_exp[0],v+k*mass_exp[1])==(0,0))
            assert exponent == (-1 if pair==(i,j) else 0)
    print('rotation',rot,'mass',mass,'faces 54; second poles 612; residue theorem 54/54')
    print('each patch and axis: 18 finite locations; 6 rotation-only; swapped sums agree')
    print('36 rotation-only flags: six symbolic sextets; private-pole matrix -identity')


if __name__ == '__main__':
    audit(2,7,19)
    audit(3,5,23)
