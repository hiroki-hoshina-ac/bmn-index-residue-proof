"""Enumerate three-color instantons before taking either vacuum-flux face."""
from fractions import Fraction as Q
from collections import Counter
from itertools import product
from math import prod
from kkkl_partial_flux_faces import PAIRS,local,perturb
from kkkl_rank_one_faces import add_factor,angular,diagrams,residue
from kkkl_u3_trial import sectors


def patch_rows(rot,m,i,d,flux):
    for x in range(d+1):
        for y in range(d-x+1):
            for parts in product(diagrams(x),diagrams(y),diagrams(d-x-y)):
                yield local(rot,m,i,parts,flux)


def vacuum(rot,m,k):
    tables=[[[*patch_rows(rot,m,i,d,(2,0,-2))] for d in range(k+1)] for i in range(3)]
    counts=Counter()
    sums=Counter()
    _,_,pert=perturb(rot,m)
    for x in range(k+1):
        for y in range(k-x+1):
            for terms in product(tables[0][x],tables[1][y],tables[2][k-x-y]):
                scale=prod(t[0] for t in terms)
                weights=[Counter() for _ in PAIRS]
                for _,_,locations in terms:
                    for w,h in zip(weights,locations):w.update(h)
                active=tuple(i for i,w in enumerate(weights) if w)
                counts[active]+=1
                assert active in ((),(0,),(1,))
                sums['origin']+=scale
                for j in active:
                    factors=pert.copy()
                    for _,fs,_ in terms:factors.update(fs[j])
                    pref=scale*prod((-1/r)**e for r,e in factors.items() if e)
                    add_factor(factors,Q(0),-1)
                    for r,w in weights[j].items():
                        sums['face'+str(j)]+=w*residue(pref,factors,r)
    return counts,sums


if __name__=='__main__':
    for a,b,m in [(2,7,19),(3,5,23)]:
        rot=(Q(a),Q(b),Q(1,a*b));m=Q(m)
        for d in (4,5):
            counts,sums=vacuum(rot,m,d)
            reduced=sectors(rot,m,d)
            assert sums['origin']==reduced['vacuum_origin']
            assert sums['face0']==sums['face1']
            assert sums['face0']+sums['face1']==reduced['vacuum_faces']
            print('rot=',(a,b),'m=',m,'d=',d,'counts=',dict(counts),'face sum=',sums['face0']+sums['face1'],flush=True)
