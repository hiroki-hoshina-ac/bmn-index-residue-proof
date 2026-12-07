"""One-variable residues of CP2 fixed-point terms, including coincident poles.

KKKL (2.78)-(2.80), (3.59), (3.67); optionally evaluate the angular prescription
of BM v1 (D.1) term by term. Rotations are positive rationals of product one.
No data about the enumerated index enter the weights.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import prod
from kkkl_mixed_flux_four_boxes import box_data

@lru_cache(None)
def diagrams(k):
    def partition(rest, limit):
        if not rest:
            yield ()
        for i in range(min(limit,rest),0,-1):
            for tail in partition(rest-i,i):
                yield (i,)+tail
    return tuple(partition(k,k))


@dataclass
class Term:
    scale: Q
    factors: Counter
    locations: dict


def add_factor(counts,r,e):
    counts[r]+=e
    if not counts[r]:
        del counts[r]


def angular(a,b,n):
    if min(a,b)<n:
        return Q(0)
    if a==b==n:
        return Q(1,3)
    if min(a,b)==n:
        return Q(1,2)
    return Q(1)


def vertex(rots,m,n,i,shapes):
    """Factors use z_global. Each recorded local point is in z_i=z/s_i**n."""
    s=rots[i]
    t1,t2=(rots[(i+j)%3]/s for j in (1,2))
    A,B,C=m*s**2,s/m,s**3
    k=sum(sum(shape) for shape in shapes)
    scale=s**k
    factors=Counter()
    labels={}
    for u,v,weight in box_data(shapes,t1,t2):
        if u==v:
            scale*=((1-A*weight)*(1-B*weight))/((1-weight)*(1-C*weight))
            continue
        # Exponents of weight are obtained below from the same box convention.
        if u<v:
            coeff=weight/s**n
            for fac,e in ((A,1),(B,1),(Q(1),-1),(C,-1)):
                add_factor(factors,1/(fac*coeff),e)
        else:
            coeff=weight*s**n
            for fac,e in ((A,1),(B,1),(Q(1),-1),(C,-1)):
                add_factor(factors,fac*coeff,e)
        # A*B=C, so the product of the leading coefficients is one.
    for u,shape in enumerate(shapes):
        for v,other in enumerate(shapes):
            if u==v:
                continue
            for row,width in enumerate(shape):
                for col in range(width):
                    x=-(width-col-1)
                    y=sum(w>col for w in other)-row
                    # C=(t1*t2)^(-1).
                    for a,b in ((x,y),(x-1,y-1)):
                        if u<v:
                            a,b=-a,-b
                        r=s**n*t1**a*t2**b
                        if factors.get(r,0)<0:
                            assert r not in labels or labels[r]==(a,b)
                            labels[r]=(a,b)
    return Term(scale,factors,labels)


def measure(rots,m,n):
    if n==0:
        return Q(1,2),Counter({Q(1):2,Q(0):-2})
    assert n==2
    factors=Counter({Q(0):-1})
    for s in rots:
        for zero in (s**2,1/s):add_factor(factors,zero,1)
        add_factor(factors,m*s,-1)
    add_factor(factors,1/m,-1)
    return m*m,factors


def residue(scale,factors,pole):
    order=-factors.get(pole,0)
    if order<=0 or not scale:
        return Q(0)
    # Coefficient of delta^(order-1) in product (pole-r+delta)^e.
    constant=scale
    logs=[Q(0)]*order
    for r,e in factors.items():
        if r==pole or not e:continue
        d=pole-r
        constant*=d**e
        for h in range(1,order):
            logs[h]+=e*(-1)**(h-1)/d**h
    jet=[Q(1)]
    for h in range(1,order):
        jet.append(sum(logs[j]*jet[h-j] for j in range(1,h+1))/h)
    return constant*jet[-1]


def contributions(rot,m,n,k,spectator=False):
    """Return origin and finite-pole contributions under BM (D.1) separately."""
    scale0,F0=measure(rot,m,n)
    tables=[]
    extra=[Q(1)]+[Q(0)]*k
    for i,s in enumerate(rot):
        rows=[]
        for degree in range(k+1):
            rows.append([vertex(rot,m,n,i,shapes)
                         for u in range(degree+1)
                         for shapes in product(diagrams(u),diagrams(degree-u))])
        tables.append(rows)
        if spectator:
            ab=[sum(vertex(rot,m,n,i,(p,)).scale for p in diagrams(d)) for d in range(k+1)]
            extra=[sum(extra[d-j]*ab[j] for j in range(d+1)) for d in range(k+1)]
    grouped=Counter()
    for sizes in product(range(k+1),repeat=3):
        rem=k-sum(sizes)
        if rem<0 or not extra[rem]:
            continue
        for terms in product(*(table[d] for table,d in zip(tables,sizes))):
            scale=scale0*extra[rem]*prod(v.scale for v in terms)
            if not scale:continue
            factors=F0.copy()
            weights=Counter()
            for term in terms:
                factors.update(term.factors)
                for p,(a,b) in term.locations.items():
                    weights[p]+=angular(a,b,n)
            grouped[0]+=residue(scale,factors,0)
            for p,w in weights.items():
                if w:
                    grouped[p]+=w*residue(scale,factors,p)
    return {p:v for p,v in grouped.items() if v}


if __name__=='__main__':
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument('degree',type=int)
    parser.add_argument('flux',type=int,choices=(0,2))
    parser.add_argument('--rot',type=int,nargs=2,default=(2,7))
    parser.add_argument('--mass',type=Q,default=Q(19))
    parser.add_argument('--spectator',action='store_true')
    args=parser.parse_args()
    a,b=map(Q,args.rot);rot=(a,b,1/(a*b))
    g=contributions(rot,args.mass,args.flux,args.degree,args.spectator)
    print('origin',g.get(0,0),'finite',sum(v for p,v in g.items() if p))
    print('finite poles',sorted(p for p in g if p))
