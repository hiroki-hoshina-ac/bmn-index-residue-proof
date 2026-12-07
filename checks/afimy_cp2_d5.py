"""Independent d=5 target from AFIMY 2007.05213 (83), (86), (91), (96).
Compare with a previously generated U(3) JSON table. Uses integer monomials.
"""
from collections import Counter
import json
import sys

MAX = 5
ONE = (0,0,0,0)
X = (1,0,0,0)
Y = (2,1,1,1)
P = ((1,1,0,0),(1,0,1,0),(1,0,0,1))

def add(*keys):
    return tuple(map(sum, zip(*keys)))

def multiply(left,right):
    ans = Counter()
    for i, a in left.items():
        for j, b in right.items():
            if i[0]+j[0] <= MAX:
                ans[add(i,j)] += a*b
    return ans

def kk_letter():
    numerator = Counter((X,Y))
    for i in range(3):
        numerator[add(P[i-1],P[i-2])] -= 1
        numerator[add(X,Y,P[i])] += 1
    for scalar in (X,Y):
        numerator[add(X,Y,scalar)] -= 1
    for key in (X,Y,*P):
        geometric = {tuple(k*z for z in key):1 for k in range(MAX//key[0]+1)}
        numerator = multiply(numerator,geometric)
    return numerator

def pe(letter):
    # Every bosonic letter yields 1/(1-M), every negative letter yields 1-M.
    out = Counter({ONE:1})
    for key, count in letter.items():
        if not count:
            continue
        if count < 0:
            factor = {ONE:1,key:-1}
        else:
            factor = {tuple(k*z for z in key):1 for k in range(MAX//key[0]+1)}
        for _ in range(abs(count)):
            out = multiply(out,factor)
    return out

def u3():
    # x^3 PE[i_x] = -x^4(1+x+sum p - sum pp/x + y/x)+O(h^6).
    # y-brane contribution starts above d=5 after continuing negative modes.
    x4 = (4,0,0,0)
    minus_x = (-1,0,0,0)
    correction = Counter({ONE:1,x4:-1,add(x4,X):-1,add(x4,Y,minus_x):-1})
    for i, p in enumerate(P):
        correction[add(x4,p)] -= 1
        correction[add(x4,P[i-1],P[i-2],minus_x)] += 1
    return multiply(pe(kk_letter()),correction)

if __name__ == "__main__":
    with open(sys.argv[1],encoding="utf-8") as f:
        data = json.load(f)
    assert (data["N"],data["d"]) == (3,5)
    expected = {tuple(t[:3]):t[3] for t in data["terms"]}
    got = {key[1:]:coef for key,coef in u3().items() if key[0]==MAX and coef}
    assert got == expected, sorted(set(got.items()) ^ set(expected.items()))
    print(f"{len(got)} signed monomials match, including equality of support")
    # Diagnose what the chiral slice c=1 and perturbative slice c=0 can see,
    # conditionally on permutation symmetry and the independently obtained support.
    from itertools import permutations
    from sympy import Matrix
    orbits = sorted({tuple(sorted(key)) for key in got})
    members = [set(permutations(rep)) for rep in orbits]
    pairs = sorted({(i,j) for i,j,k in got})
    chiral = Matrix([[sum((i,j)==pair for i,j,k in orbit) for orbit in members]
                     for pair in pairs])
    perturbative = Matrix([[int((*pair,0) in orbit) for orbit in members]
                           for pair in pairs])
    restricted = chiral.col_join(perturbative)
    diagnostics = [(2,2,2),(2,2,3)]
    probes = Matrix([[int(rep==key) for rep in orbits] for key in diagnostics])
    assert (len(orbits),chiral.rank(),restricted.rank()) == (18,11,16)
    assert restricted.col_join(probes).rank() == len(orbits)
    assert [got[key] for key in diagnostics] == [-3,2]
    print("Orbit ranks 11 -> 16 -> 18. Independent target coefficients: -3, +2.")
