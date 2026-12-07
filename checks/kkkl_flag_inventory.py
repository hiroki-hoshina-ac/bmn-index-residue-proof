"""Classify instanton poles on the second variable after an admitted vacuum face."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import prod
from kkkl_audit_u3_faces import patch_rows
from kkkl_partial_flux_faces import perturb,normalized_value


def long_measure(rot,m):
    f=Counter()
    for d,factor,e in [(4,1,1),(1,1,1),(3,m,-1),(2,1/m,-1)]:
        for i in range(d+1):
            for j in range(d-i+1):
                f[factor*rot[0]**i*rot[1]**j*rot[2]**(d-i-j)]+=e
    return f


def count(rot,m):
    tabs=[[[*patch_rows(rot,m,i,d,(2,0,-2))] for d in range(6)] for i in range(3)]
    totals=Counter()
    for a in range(6):
        for b in range(6-a):
            for terms in product(tabs[0][a],tabs[1][b],tabs[2][5-a-b]):
                w=[Counter() for _ in range(2)]
                for _,_,ws in terms:
                    for j in (0,1):w[j].update(ws[j])
                for j,ws in enumerate(w):
                    for p,angle in ws.items():
                        if not angle:continue
                        totals['terms']+=1
                        short=perturb(rot,m)[2]
                        long=long_measure(rot,m)
                        instanton=Counter()
                        for _,fs,_ in terms:
                            short.update(fs[1-j]);instanton.update(fs[2])
                        for r,e in instanton.items():
                            if e>=0:continue
                            # The pole in v=zw restricts to the second holonomy r/p.
                            totals['raw']+=1
                            if e+long[r]>=0:totals['cancelled_by_long_measure']+=1
                            elif e+long[r]+short[r/p]>=0:totals['cancelled_on_face']+=1
                            else:
                                totals['survives']+=1
                                first=perturb(rot,m)[2]
                                for _,fs,_ in terms:first.update(fs[j])
                                assert first.pop(p)==-1
                                restricted=short.copy()
                                for root in long.keys()|instanton.keys():
                                    restricted[root/p]+=long[root]+instanton[root]
                                assert restricted.pop(r/p)==-1
                                # Two negative simple-residue signs multiply to +1.
                                val=prod(term[0] for term in terms)*normalized_value(first,p)
                                val*=normalized_value(restricted,r/p)
                                totals['bare_iterated_sum']+=val
                                totals['first_angle_times_sum']+=angle*val
    return totals


if __name__=='__main__':
    for a,b,m in [(2,7,19),(3,5,23)]:
        print((a,b,m),count((Q(a),Q(b),Q(1,a*b)),Q(m)))
