"""Prove three identities between ordered mixed periods as rational functions.

Each term of the logarithmic derivative is folded into the canonical signed
monomial/binomial product. Equal keys therefore cancel before any evaluation.
The distinct primes encode formal exponents, not values used for a fit.
"""
from collections import Counter
from math import prod
from fractions import Fraction as Q
from itertools import product
from kkkl_cross_flag_walls import patch_rows,fingerprint
from kkkl_flag_inventory import long_measure
from kkkl_triple_flag_jets import family, periods
from kkkl_partial_flux_faces import perturb
from kkkl_moving_faces import tag
from kkkl_first_face_factorization import Binomials

def ordered_period_products(rot,m,labs=None,axis=0,partial=False,patch_degree=None, group_degrees=False, degree=None):
    if degree is None:
        degree=2 if partial else 5
    flux=(1,0,-1) if partial else (2,0,-2)
    if labs is None:
        labs={k:v for k,v in family(rot,5).items() if v[0]=='mixed' and not v[3]}
    sums={lab:Counter() for lab in labs.values()}
    if group_degrees:
        sums = {}
    flags=Counter()
    tabs=[[list(patch_rows(rot,m,i,k,flux)) for k in range(degree+1)] for i in range(3)]
    measures=perturb(rot,m)
    near=measures[0] if partial else measures[2]
    distant=measures[2] if partial else long_measure(rot,m)
    primes=(int(rot[0]),int(rot[1]),int(m))
    for a in range(degree+1):
        for b in range(degree+1-a):
            if patch_degree is not None:
                patch, size = patch_degree
                if (a, b, degree-a-b)[patch] != size:
                    continue
            for terms in product(tabs[0][a],tabs[1][b],tabs[2][degree-a-b]):
                fs=[near.copy(),near.copy(),distant.copy()]
                for _,f,_,_ in terms:
                    for dst,src in zip(fs,f):dst.update(src)
                for (p,q),lab in labs.items():
                    rs=(p,q,p*q)
                    e=[f.get(r,0) for f,r in zip(fs,rs)]
                    ef,es,el=e[axis],e[1-axis],e[2]
                    if sum(e)>-2 or ef>=0:continue
                    assert sum(e) in (-2,-3)
                    # Expand the iterated residue in logarithmic coordinates.
                    # log holds coefficients of the regular first derivatives.
                    ct=0
                    log=[0,0,0]
                    if ef==-1:
                        if es+el==-1:ct=1
                        elif es+el==-2:log=[0,1,1]
                    elif ef==-2:
                        if es+el==-1:log=[1,el,1+el]
                        elif es+el==0:ct=el
                    if axis:
                        log[0],log[1]=log[1],log[0]
                    if not ct and not any(log):continue
                    if group_degrees:
                        lab = (lab, (a,b,degree-a-b))
                        sums.setdefault(lab, Counter())
                    flags[lab]+=1
                    reduced=[{r:v for r,v in f.items() if r!=rr} for f,rr in zip(fs,rs)]
                    sig,_=fingerprint(rot,m,tuple(t[3] for t in terms),*reduced,p,p*q)
                    sign,mono,factors=sig
                    if partial:
                        shift=tag(m*m/(p*q),primes)
                        mono=tuple(a+b for a,b in zip(mono,shift))
                        ct-=log[0]+log[1]
                    mult=sign*(-1 if sum(e)%2 else 1)
                    sig=(1,mono,factors)
                    # log(1-exp(u)) after removing its zero contributes 1/2.
                    c=ct+sum(Q(n*k,2) for n,k in zip(e,log))
                    sums[lab][sig]+=mult*c
                    for coef,r,fs0 in zip(log,rs,reduced):
                        if not coef:continue
                        for rr,n in fs0.items():
                            if not n: continue
                            point=r/rr
                            term=Binomials(primes,sig)
                            term.binomial(point,-1)
                            for l,k in enumerate(tag(point,primes)):term.mono[l]+=k
                            sign,mono,fac=term.signature()
                            sums[lab][1,mono,fac]-=coef*mult*n*sign
    return sums,flags

def evaluate(terms, params):
    def monomial(exponents):
        return prod(x**n for x,n in zip(params,exponents))
    return sum(c*sign*monomial(mono)*prod((1-monomial(vec))**n for vec,n in factors)
               for (sign,mono,factors),c in terms.items() if c)


def audit():
    sums,flags=ordered_period_products((Q(2),Q(7),Q(1,14)),Q(19))
    for a,b,m in ((2,7,19),(3,5,23)):
        geometric=periods(a,b,m,5)
        for lab,terms in sums.items():
            assert evaluate(terms,tuple(map(Q,(a,b,m))))==geometric[lab][0]
    for i in range(3):
        j,k=[l for l in range(3) if l!=i]
        left,right=(('mixed',i,l,0) for l in (j,k))
        assert flags[left]==flags[right]==17
        diff=sums[left].copy()
        diff.subtract(sums[right])
        assert not any(diff.values())
        print('i',i,'fixed terms 17+17; unmatched formal products 0',flush=True)


if __name__=='__main__':
    audit()

