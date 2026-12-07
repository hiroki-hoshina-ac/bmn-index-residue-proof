"""U(3), flux (1,0,-1), KKKL (3.70): origin, single faces and intersections.
The finite-pole weights are the trial product of BM (D.1) for two simple roots.
The tests report the components separately.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import prod
from kkkl_rank_one_faces import add_factor, angular, diagrams, residue

PAIRS=((0,1),(1,2),(0,2))


def local(rots,m,i,shapes,flux=(1,0,-1)):
    s=rots[i]
    t1,t2=(rots[(i+j)%3]/s for j in (1,2))
    A,B,C=m*s*s,s/m,s**3
    scale=s**sum(sum(x) for x in shapes)
    factors=[Counter() for _ in PAIRS]
    weights=[Counter() for _ in PAIRS]
    for u,shape in enumerate(shapes):
        for v,other in enumerate(shapes):
            for row,width in enumerate(shape):
                for col in range(width):
                    x=col+1-width
                    y=sum(w>col for w in other)-row
                    base=t1**x*t2**y
                    if u==v:
                        scale*=((1-A*base)*(1-B*base))/((1-base)*(1-C*base))
                        continue
                    pair=PAIRS.index(tuple(sorted((u,v))))
                    n=abs(flux[u]-flux[v])
                    # Each cross factor is normalized to one at X=0.
                    for c,e in ((A,1),(B,1),(Q(1),-1),(C,-1)):
                        z=s**n*(1/(c*base) if u<v else c*base)
                        add_factor(factors[pair],z,e)
                    for a,b in ((x,y),(x-1,y-1)):
                        if u<v:a,b=-a,-b
                        z=s**n*t1**a*t2**b
                        weights[pair][z]=angular(a,b,n)
    for idx in range(3):
        weights[idx]={r:w for r,w in weights[idx].items() if w and factors[idx].get(r,0)<0}
    return scale,factors,weights


def perturb(rots,m):
    first=Counter()
    for s in rots:add_factor(first,s,1)
    add_factor(first,m,-1)
    long=Counter()
    for s in rots:
        add_factor(long,s**2,1)
        add_factor(long,1/s,1)
        add_factor(long,m*s,-1)
    add_factor(long,1/m,-1)
    return first,first,long


def slope(f):
    return -sum(e/r for r,e in f.items() if e)


def normalized_value(f,x):
    return prod((1-x/r)**e for r,e in f.items() if e)


def face_res(f,r,other_slope,long_slope):
    # Other variable gives the derivative of R_other(w) R_long(z*w) at w=0.
    pref=prod((-1/p)**e for p,e in f.items() if e)
    g=f.copy()
    add_factor(g,Q(0),-2)
    result=other_slope*residue(pref,g,r)
    add_factor(g,Q(0),1)
    return result+long_slope*residue(pref,g,r)


def compute(rots,m,k):
    # At d<=5 the relative origin measure is m^2 dz dw/(z^2 w^2).
    assert 0<=k<=2
    tables=[]
    for i in range(3):
        table=[]
        for d in range(k+1):
            table.append([local(rots,m,i,shapes) for u in range(d+1)
                          for v in range(d-u+1)
                          for shapes in product(diagrams(u),diagrams(v),diagrams(d-u-v))])
        tables.append(table)
    sums=Counter()
    for a in range(k+1):
        for b in range(k-a+1):
            for terms in product(tables[0][a],tables[1][b],tables[2][k-a-b]):
                factors=[f.copy() for f in perturb(rots,m)]
                weights=[Counter() for _ in PAIRS]
                scale=m*m
                for c,g,h in terms:
                    scale*=c
                    for i in range(3):
                        factors[i].update(g[i])
                        weights[i].update(h[i])
                if not scale:continue
                assert not weights[2]
                f,g,h=factors
                df,dg,dh=map(slope,factors)
                sums['origin']+=scale*(df*dg+dh)
                for idx,(u,v) in enumerate(((f,dg),(g,df))):
                    for r,weight in weights[idx].items():
                        sums['face'+str(idx)]+=weight*scale*face_res(u,r,v,dh)
                for r,wr in weights[0].items():
                    for s,ws in weights[1].items():
                        if f[r]>=0 or g[s]>=0:continue
                        assert f[r]==g[s]==-1
                        assert h[r*s]>=0, 'dependent third pole'
                        if h[r*s]>0:continue
                        # res of (1-z/r)^(-1) dz/z^2 is -1/r.
                        fu={x:e for x,e in f.items() if x!=r}
                        gu={x:e for x,e in g.items() if x!=s}
                        sums['intersection']+=scale*wr*ws*normalized_value(fu,r)*normalized_value(gu,s)*normalized_value(h,r*s)/(r*s)
    return sums


if __name__=='__main__':
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument('k',type=int)
    parser.add_argument('--rot',nargs=2,type=Q,default=(Q(2),Q(7)))
    parser.add_argument('--mass',type=Q,default=Q(19))
    args=parser.parse_args()
    a,b=args.rot
    print(compute((a,b,1/(a*b)),args.mass,args.k))
