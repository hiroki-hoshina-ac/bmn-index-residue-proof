"""Ordered logarithmic residues at every rotation-only vacuum intersection.

Points are enumerated per summand. If a summand has fewer than two distinct
pole directions at a point, its two-dimensional iterated periods vanish.
The two coordinates are z,w. The long-first period is R_z-R_w.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import permutations, product
from math import prod
from functools import lru_cache
from kkkl_cross_flag_walls import patch_rows
from kkkl_partial_flux_faces import perturb
from kkkl_flag_inventory import long_measure
from kkkl_triple_flag_jets import family, local_series
from kkkl_moving_faces import tag


def first_short(ef,es,el,gf,gs,gl):
    if ef == -1:
        if es+el == -1:
            return 1
        if es+el == -2:
            return gs+gl
    if ef == -2:
        if es+el == -1:
            return gf+gl+el*(gs+gl)
        if es+el == 0:
            return el
    return 0


def inventory(rot,mass,d,partial=False,include_mass=False):
    flux=(1,0,-1) if partial else (2,0,-2)
    tables=[[list(patch_rows(rot,mass,i,k,flux)) for k in range(d+1)] for i in range(3)]
    measures=perturb(rot,mass)
    near=measures[0] if partial else measures[2]
    distant=measures[2] if partial else long_measure(rot,mass)
    by_point=defaultdict(lambda: [Q(0),Q(0)])
    for a in range(d+1):
        for b in range(d+1-a):
            for rows in product(tables[0][a],tables[1][b],tables[2][d-a-b]):
                fs=[near.copy(),near.copy(),distant.copy()]
                for _,f,_,_ in rows:
                    for dst,src in zip(fs,f):
                        dst.update(src)
                roots=[[r for r,n in f.items() if n<0 and (include_mass or (r.numerator%mass and r.denominator%mass))] for f in fs]
                points=set(product(roots[0],roots[1]))
                points.update((z,t/z) for z,t in product(roots[0],roots[2]))
                points.update((t/w,w) for w,t in product(roots[1],roots[2]))
                scale=prod(row[0] for row in rows)
                @lru_cache(None)
                def jet(i,r,derivative):
                    return local_series(fs[i],r,derivative)
                for z,w in points:
                    vals=by_point[z,w]
                    rs=(z,w,z*w)
                    e=[f.get(r,0) for f,r in zip(fs,rs)]
                    deg=sum(e)
                    if deg>-2:
                        continue
                    assert deg>=-3 and min(e)>=-2
                    terms=[jet(i,r,deg==-3) for i,r in enumerate(rs)]
                    pref=scale*prod(c for c,_ in terms)
                    g=[v for _,v in terms]
                    if partial:
                        # dz/z dw/w times m^2/(zw) shifts both log derivatives.
                        pref*=mass**2/(z*w)
                        g[0]-=1
                        g[1]-=1
                    for i in (0,1):
                        j=1-i
                        vals[i]+=pref*first_short(e[i],e[j],e[2],g[i],g[j],g[2])
    assert all(by_point.get((w,z),[0,0])==[b,a] for (z,w),(a,b) in by_point.items())
    return by_point


def orbit_key(z,w):
    # Fixed exponent sum 2 for each adjacent root makes permutations exact.
    def triple(p):
        a,b=p
        assert (2-a-b)%3==0
        k=(2-a-b)//3
        return (a+k,b+k,k)
    z,w=triple(z),triple(w)
    return min((tuple(q[i] for i in perm),tuple(r[i] for i in perm))
               for perm in permutations(range(3)) for q,r in ((z,w),(w,z)))


def summarize(rot,mass,d):
    data=inventory(rot,Q(mass),d)
    known=family(rot,d)
    table=Counter()
    signatures={}
    primes=tuple(map(int,rot[:2]))
    for (z,w),(a,b) in data.items():
        order=(bool(a),bool(b),a!=b)
        table[order]+=1
        if all(order):
            signatures[tag(z,primes),tag(w,primes)]=1
    assert len(data)=={4:1722,5:3765}[d]
    assert len(signatures)=={4:30,5:78}[d]
    print(rot[:2],mass,'degree',d,'all locations',len(data),'period types',sorted(table.items()),flush=True)
    print('all three nonzero:',len(signatures),'previous triple centers included:',
          sum(bool(data[p][0] and data[p][1] and data[p][0]!=data[p][1]) for p in known),flush=True)
    orbits=Counter(orbit_key(*pair) for pair in signatures)
    for key,n in sorted(orbits.items()):
        print(key,n,flush=True)
    return table,signatures


if __name__=='__main__':
    from argparse import ArgumentParser
    ap=ArgumentParser()
    ap.add_argument('degree',type=int,choices=(4,5))
    args=ap.parse_args()
    results=[summarize((Q(a),Q(b),Q(1,a*b)),m,args.degree) for a,b,m in ((2,7,19),(3,5,23))]
    assert results[0]==results[1]
