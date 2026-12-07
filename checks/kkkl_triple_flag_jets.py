"""Exact second homogeneous term and ordered periods at vacuum triple poles.

Use a finite local logarithm at the center. dz/z dw/w = du dv there.
Each of the three iterated periods is in coordinates in which the normal
comes first; the long-first period fixes u while taking the residue in u+v.
"""
from fractions import Fraction as Q
from itertools import product
from math import comb, prod

from kkkl_cross_flag_walls import patch_rows
from kkkl_flag_inventory import long_measure
from kkkl_partial_flux_faces import perturb


def local_series(f, x, jet):
    e = f.get(x,0)
    c = Q(-1 if e%2 else 1)
    deriv = Q(e,2)
    for r,n in f.items():
        if r==x or not n:
            continue
        y=x/r
        c *= (1-y)**n
        if jet:
            deriv += n*y/(y-1)
    return c,deriv


def family(rot, degree):
    centers = {(s**5,s**5):('diag',i) for i,s in enumerate(rot)}
    if degree == 5:
        for i,si in enumerate(rot):
            for j,sj in enumerate(rot):
                if i==j:
                    continue
                p,q=si**3*sj**2,si**6/sj
                centers[p,q]=('mixed',i,j,0)
                centers[q,p]=('mixed',i,j,1)
    return centers


def periods(a,b,mass,d,strip=False):
    rot=tuple(map(Q,(a,b)))+(Q(1,a*b),)
    mass=Q(mass)
    centers=family(rot,d)
    tabs=[[list(patch_rows(rot,mass,i,k,(2,0,-2))) for k in range(d+1)] for i in range(3)]
    near=perturb(rot,mass)[2]
    distant=long_measure(rot,mass)
    if strip:
        # All negative perturbative exponents depend on mass. All positive
        # exponents are rotation-only. Keep the latter inside the Y sum.
        near=+near
        distant=+distant
    leading={lab:[Q(0)]*4 for lab in centers.values()}
    coeff={lab:[Q(0)]*5 for lab in centers.values()}
    ordered={lab:[Q(0),Q(0)] for lab in centers.values()}
    for x in range(d+1):
        for y in range(d+1-x):
            for row in product(tabs[0][x],tabs[1][y],tabs[2][d-x-y]):
                fs=[near.copy(),near.copy(),distant.copy()]
                for _,f,_,_ in row:
                    for dst,src in zip(fs,f):
                        dst.update(src)
                for (p,q),lab in centers.items():
                    rs=(p,q,p*q)
                    e=[f.get(r,0) for f,r in zip(fs,rs)]
                    power=sum(e)
                    if power > -2:
                        continue
                    assert power in (-2,-3) and min(e)>=-2
                    jets=[local_series(f,r,power==-3) for f,r in zip(fs,rs)]
                    pref=prod(t[0] for t in row)*prod(c for c,_ in jets)
                    # Separate calculation: first integrate the normal to
                    # z=p or w=q. A simple pole takes the value of the other
                    # factors. A double pole takes their first derivative.
                    for axis in range(2):
                        ef,es,el=e[axis],e[1-axis],e[2]
                        gf,gs,gl=jets[axis][1],jets[1-axis][1],jets[2][1]
                        val=0
                        if ef==-1:
                            if es+el==-1:
                                val=1
                            elif es+el==-2:
                                val=gs+gl
                        elif ef==-2:
                            if es+el==-1:
                                val=gf+gl+el*(gs+gl)
                            elif es+el==0:
                                val=el
                        ordered[lab][axis] += pref*val
                    if power==-3:
                        for l in range(e[2]+3):
                            leading[lab][e[1]+2+l] += pref*comb(e[2]+2,l)
                    if power==-2:
                        pol=(1,)
                    else:
                        g,h,k=[deriv for _,deriv in jets]
                        pol=(g+k,h+k)
                    for j,v in enumerate(pol):
                        for l in range(e[2]+3):
                            coeff[lab][e[1]+2+l+j] += pref*v*comb(e[2]+2,l)
    results={}
    for lab,P in sorted(coeff.items()):
        # Residues in projective slope v/u at 0,-1,infinity.
        wfirst=P[1]-2*P[0]
        longfirst=sum((2-i)*(-1)**i*p for i,p in enumerate(P))
        zfirst=P[3]-2*P[4]
        assert (zfirst,wfirst)==tuple(ordered[lab])
        assert zfirst == wfirst+longfirst
        assert zfirst and wfirst
        assert bool(longfirst)==(lab[0]=='mixed')
        results[lab]=(zfirst,wfirst,longfirst)
        if not strip: print(lab,'z,w,long nonzero',tuple(bool(x) for x in (zfirst,wfirst,longfirst)),
              'same first-short periods',zfirst==wfirst,flush=True)
    for lab,(z,w,t) in results.items():
        if lab[0]=='mixed':
            other=results[(*lab[:-1],1-lab[-1])]
            assert other==(w,z,-t)
    if strip:
        for lab,P in leading.items():
            assert P==[0,P[1],P[1],0]
        return {lab:(*results[lab],P[1]) for lab,P in leading.items()}
    return results


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('degree',type=int,choices=(4,5))
    args=ap.parse_args()
    for a,b,m in ((2,7,19),(3,5,23)):
        periods(a,b,m,args.degree)
