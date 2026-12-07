"""Exact principal parts of partial-flux periods on rational rotation walls."""
from fractions import Fraction as Q
from math import factorial, prod
from collections import Counter
import sympy as sp
from kkkl_partial_first_mass import audit
from kkkl_partial_face_rank import rank

from collections import defaultdict
from math import lcm

def binomial(n,j):
    return prod(n-i for i in range(j)) // factorial(j)

def multiply(a,b):
    return [sum(a[j]*b[i-j] for j in range(i+1)) for i in range(len(a))]

def row_parts(signature,params,direction):
    sign,mono,fs=signature
    value=lambda k:prod(x**n for x,n in zip(params,k))
    slope=lambda k:sum(x*n for x,n in zip(direction,k))
    order=sum(n for k,n in fs if value(k)==1)
    if order>=0:return {}
    length=-order
    scale=sign*value(mono)
    jet=[scale*binomial(slope(mono),j) for j in range(length)]
    for k,n in fs:
        c=value(k); h=slope(k); shift=int(c==1)
        unit=[int(j==0)-c*binomial(h,j) for j in range(shift,length+shift)]
        assert unit[0]
        if n<0:
            inv=[1/unit[0]]
            for j in range(1,length):
                inv.append(-inv[0]*sum(unit[i]*inv[j-i] for i in range(1,j+1)))
            unit=inv
        for _ in range(abs(n)):
            jet=multiply(jet,unit)
    return {order+j:v for j,v in enumerate(jet)}

def unique_columns(cols):
    return [dict(items) for items in dict.fromkeys(tuple(sorted((k,w) for k,w in c.items() if w)) for c in cols)]

def walls(cols):
    from math import gcd
    ds=set()
    for c in cols:
        for _,_,fs in c:
            for (a,b,m),n in fs:
                if n<0 and not m:
                    g=gcd(a,b);ds.add((a//g,b//g))
    return sorted(ds)

def matrix(cols,ab,t,m):
    a,b=ab
    params=(t**b,t**(-a),m)
    direction=(int(a!=0),int(a==0),0)
    sigs={k for c in cols for k in c}
    entries={k:row_parts(k,params,direction) for k in sigs}
    orders=sorted(set().union(*(d.keys() for d in entries.values())))
    return [[sum(w*entries[k].get(j,0) for k,w in c.items()) for c in cols] for j in orders]


def multiply_binomial(p,k):
    r=Counter(p)
    for e,c in p.items():r[tuple(a+b for a,b in zip(e,k))]-=c
    return {e:c for e,c in r.items() if c}
def divide(p,k):
    i=next(i for i,t in enumerate(k) if t)
    assert k[i]>0
    lines=defaultdict(dict)
    for e,c in p.items():
        j=e[i]//k[i]
        anchor=tuple(a-j*b for a,b in zip(e,k))
        lines[anchor][j]=c
    out={}
    for anchor,line in lines.items():
        if sum(line.values()):raise ValueError(('uncancelled denominator',k,anchor))
        total=0
        for j in range(min(line),max(line)):
            total+=line.get(j,0)
            if total:out[tuple(a+j*b for a,b in zip(anchor,k))]=total
    return out
def expand(terms):
    rows=[(sg*w,mono,dict(f)) for (sg,mono,f),w in terms.items() if w]
    if not rows:return {}
    ds={k for _,_,f in rows for k in f}
    mins={k:min(f.get(k,0) for _,_,f in rows) for k in ds}
    scale=lcm(*(Q(c).denominator for c,m,f in rows))
    out=Counter()
    for c,m,f in rows:
        p={m:int(c*scale)}
        for k,n in mins.items():
            for _ in range(f.get(k,0)-n):p=multiply_binomial(p,k)
        out.update(p)
    p={e:c for e,c in out.items() if c}
    for k,n in mins.items():
        for _ in range(abs(n)):p=(divide if n<0 else multiply_binomial)(p,k)
    return {e:Q(c,scale) for e,c in p.items()}

def linear_combination(cols, weights):
    out = Counter()
    for col, weight in zip(cols, weights):
        for signature, coefficient in col.items():
            out[signature] += Q(weight)*coefficient
    return out


def check():
    cols = unique_columns(audit(2, 7, 19, True))
    mass, _ = rank((Q(2), Q(7)), cols)
    ranks = [mass.to_DM().rank()]
    for wall in walls(cols):
        rows = matrix(cols, wall, Q(2), Q(19))
        if rows:
            mass = mass.col_join(sp.Matrix(rows))
        ranks.append(mass.to_DM().rank())
    assert ranks == [8, 11, 14, 14]
    kernel = mass.nullspace()
    images = [expand(linear_combination(cols, 3*v)) for v in kernel]
    assert [len(p) for p in images] == [0, 0, 0, 1613]
    poly = images[-1]
    print('mass and rotation ranks',ranks,'kernel images',list(map(len,images)))
    print('final vector (three times RREF free vector)',tuple(3*kernel[-1]))
    print('mass exponent range',min(k for i,j,k in poly),max(k for i,j,k in poly))
    proj = poly.get((0,0,-1),0), poly.get((-1,-1,-2),0)
    assert proj == (-4,0)
    print('signed charge projection',proj)
    return poly


if __name__ == '__main__':
    check()
