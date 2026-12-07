"""Quadratic mass collisions of opposite-moving poles in the universal first face.

At a fixed pair of rational rotations a residue at m^2=d lies in Q[m]/(m^2-d).
Store both rational coefficients, summing every collision at the same d before
testing a putative constant weighting. The old rotation-only flags have only
linear mass denominators at the chosen rotations.
"""
from collections import defaultdict
from fractions import Fraction as Q
from math import isqrt
import sympy as sp
from kkkl_moving_faces import families


def mult(x,y,d):
    a,b=x
    u,v=y
    return (a*u+d*b*v,a*v+b*u)


def power(x,k,d):
    if k<0:
        a,b=x
        norm=a*a-d*b*b
        assert norm, 'unexpected neutral denominator'
        return power((a/norm,-b/norm),-k,d)
    ans=(Q(1),Q(0))
    while k:
        if k%2:
            ans=mult(ans,x,d)
        x=mult(x,x,d)
        k//=2
    return ans


def monomial(coeff,k,d):
    a=coeff*d**(k//2)
    return (0,a) if k%2 else (a,0)


def principal(signature,rot,d):
    sign,(u,v,k),factors=signature
    ans=monomial(sign*rot[0]**u*rot[1]**v,k,d)
    order=0
    for (u,v,k),n in factors:
        c=rot[0]**u*rot[1]**v
        a,b=monomial(c,k,d)
        unit=(1-a,-b)
        if unit==(0,0):
            # 1-c*m^k ~ -(k/2)/d * (m^2-d) whenever m^k=c^-1.
            assert k!=0 and k%2==0
            order+=n
            unit=(-Q(k,2)/d,0)
        ans=mult(ans,power(unit,n,d),d)
    assert order>=-1
    return ans if order==-1 else (0,0)


def moving_data(rot):
    mass=Q(19)
    grouped=families(rot,mass)
    # Patch 0 and axis 0 represent every class.
    columns=[]
    for (axis,i,(a,b,k)),terms in sorted(grouped.items()):
        if axis or i or not k:
            continue
        root=rot[0]**a*rot[1]**b/rot[i]**2
        columns.append((k,root,terms))
    assert len(columns)==12
    return columns


def constraints(rot):
    columns=moving_data(rot)
    pairs=defaultdict(list)
    for i,(s,a,_) in enumerate(columns):
        if s!=1:
            continue
        for j,(t,b,_) in enumerate(columns):
            if t==-1:
                pairs[b/a].append((i,j))
    rows=[]
    edges=[]
    for d,collisions in sorted(pairs.items()):
        assert isqrt(d.numerator)**2!=d.numerator or isqrt(d.denominator)**2!=d.denominator
        coeff=[]
        for _,_,terms in columns:
            parts=[(n,principal(sig,rot,d)) for sig,n in terms.items()]
            coeff.append(tuple(sum(n*p[l] for n,p in parts) for l in (0,1)))
        assert all(coeff[i]==tuple(-a for a in coeff[j]) for i,j in collisions)
        assert all(not any(c) for j,c in enumerate(coeff) if all(j not in pair for pair in collisions))
        edges.extend((i,j) for i,j in collisions if any(coeff[i]))
        rows.extend([[v[l] for v in coeff] for l in (0,1)])
    M=sp.Matrix(rows)
    print('collisions',sum(map(len,pairs.values())),'divisors',len(pairs),
          'nonzero pair residues',len(edges),'rank',M.rank(),'kernel',12-M.rank(),flush=True)
    assert len(edges)==27 and M.shape==(42,12)
    assert M.nullspace()==[sp.ones(12,1)]
    for v in M.nullspace():
        print(tuple(v),flush=True)
    return M,columns


if __name__=='__main__':
    for a,b in ((2,7),(3,5)):
        constraints((Q(a),Q(b),Q(1,a*b)))
