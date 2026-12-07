"""Finite-field obstruction rows at generic points of each binomial pole divisor."""
from functools import lru_cache
from itertools import chain
from math import gcd, lcm, prod
from random import Random
from collections import defaultdict
import sympy as sp
from kkkl_three_period_span import binom
# p-1 is divisible by every denominator multiplicity in the exponent lattice.
P=next(2520*i+1 for i in range(10**6,10**6+2000) if sp.isprime(2520*i+1))
GEN=int(sp.primitive_root(P))
def mod(x):
    return int(x.numerator)*pow(int(x.denominator),-1,P)%P
def primitive(k):
    g=gcd(*k)
    return tuple(x//g for x in k),g
def bezout(v):
    cur=0; weights=[]
    for x in v:
        if cur==x==0:
            weights.append(0); continue
        a,b,g=map(int,sp.gcdex(cur,x))
        weights=[a*w for w in weights]+[b];cur=g
    assert sum(a*b for a,b in zip(v,weights))==1
    return weights
def wall_matrix(cols, samples=3):
    """Sample only smooth generic points of one divisor at a time.

    v is its primitive exponent, d the order of the torsion value.
    bezout(v) is a transverse direction with logarithmic slope one.
    Only negative Laurent coefficients in that direction enter the matrix.
    """
    sigs=sorted({sig for c in cols for sig,w in c.items() if w})
    binoms={k for _,_,fs in sigs for k,n in fs}
    divisors=sorted({(v,d) for _,_,fs in sigs for k,n in fs if n<0
                     for v,g in [primitive(k)] for d in sp.divisors(g)})
    incidence=defaultdict(list)
    for i,c in enumerate(cols):
        for sg,w in c.items():
            if w:incidence[sg].append((i,mod(w)))
    rows=[]; labels=[]
    for v,d in divisors:
        direction=bezout(v); expected={k for k in binoms if primitive(k)[0]==v and primitive(k)[1]%d==0}
        sel=[]
        for sg in sigs:
            order=sum(n for k,n in sg[2] if k in expected)
            if order<0:sel.append((sg,order))
        if not sel:continue
        for i in range(samples):
            rng=Random(repr((v,d,i)))
            target=(P-1)//d
            for attempt in range(8):
                exp=[rng.randrange(P-1) for _ in range(3)]
                diff=target-sum(a*b for a,b in zip(exp,v))
                exp=[a+diff*b for a,b in zip(exp,direction)]
                @lru_cache(None)
                def val(k):return pow(GEN,sum(a*b for a,b in zip(exp,k))%(P-1),P)
                if {k for k in binoms if val(k)==1}==expected:break
            else:raise AssertionError(v)
            @lru_cache(None)
            def slope(k):return sum(a*b for a,b in zip(k,direction))
            def mul(a,b):
                return [sum(a[i]*b[j-i] for i in range(j+1))%P for j in range(len(a))]
            @lru_cache(None)
            def unit(k,n,size):
                z=val(k);h=slope(k);shift=int(k in expected)
                co=[(int(j==0)-z*binom(h,j))%P for j in range(shift,size+shift)]
                if n<0:
                    inv=[pow(co[0],-1,P)]
                    for j in range(1,size):
                        inv.append(-inv[0]*sum(co[t]*inv[j-t] for t in range(1,j+1))%P)
                    co=inv
                r=[1]+[0]*(size-1)
                for _ in range(abs(n)):r=mul(r,co)
                return r
            block={}
            for sg,order in sel:
                sign,mono,fs=sg
                size=-order
                jet=[mod(sign)*val(mono)*binom(slope(mono),j)%P for j in range(size)]
                for k,n in fs:jet=mul(jet,unit(k,n,size))
                for j,z in enumerate(jet):
                    row=block.setdefault(j+order,[0]*len(cols))
                    for idx,w in incidence[sg]:row[idx]=(row[idx]+w*z)%P
            for order,row in sorted(block.items()):
                labels.append((v,d,i,order));rows.append(row)
    return labels,rows
def reduce(rows):
    """Reduced echelon basis and explicit free-column kernel over F_p."""
    basis={}
    for rr in rows:
        row=rr[:]
        for i in sorted(basis):
            if row[i]: row=[(a-row[i]*b)%P for a,b in zip(row,basis[i])]
        i=next((i for i,x in enumerate(row) if x),None)
        if i is not None:
            inv=pow(row[i],-1,P);row=[a*inv%P for a in row]
            for j in list(basis):
                sc=basis[j][i]
                if sc:basis[j]=[(a-sc*b)%P for a,b in zip(basis[j],row)]
            basis[i]=row
    n=len(rows[0]);free=[j for j in range(n) if j not in basis]
    kernel=[]
    for j in free:
        v=[0]*n;v[j]=1
        for i,row in basis.items():v[i]=-row[j]%P
        kernel.append(v)
    return sorted(basis),kernel

def partial_columns(rot):
    from fractions import Fraction as Q
    from kkkl_all_rotation_periods import inventory
    from kkkl_mixed_period_relations import ordered_period_products
    values=inventory(rot,Q(19),2,partial=True,include_mass=True)
    labels={p:p for p in values}
    left,_=ordered_period_products(rot,Q(19),labels,partial=True)
    right,_=ordered_period_products(rot,Q(19),labels,axis=1,partial=True)
    groups={}
    for point,(a,b) in values.items():
        if not (a or b): continue
        assert not (a and b and a!=b)
        col=(left if a else right)[point]
        key=tuple(sorted((k,v) for k,v in col.items() if v))
        groups.setdefault(key,[]).append(point)
    assert (len(values),sum(map(len,groups.values())),len(groups))==(405,201,96)
    return [dict(key) for key in groups]


def audit():
    from fractions import Fraction as Q
    from pathlib import Path
    from subprocess import run
    from tempfile import TemporaryDirectory
    from kkkl_partial_rotation_walls import linear_combination
    from kkkl_mixed_wall_columns import build,check
    from kkkl_three_period_span import columns
    from kkkl_quadratic_mass_poles import moving_data
    from kkkl_laurent_cert import candidate,certify
    from kkkl_binomial_identity import emit

    rot=(Q(2),Q(7),Q(1,14))
    vac=columns(rot)+[terms for _,_,terms in moving_data(rot)]
    partial=partial_columns(rot)
    mixed=build()
    check(mixed)
    _,rows=wall_matrix(vac+partial+list(mixed.values()))
    print('prime, rows, columns',P,len(rows),len(rows[0]),flush=True)
    ranks=[]
    for name,start,end in [('vacuum',0,99),('partial',99,195),
                           ('mixed',195,219),('joint',0,219)]:
        piv,kernel=reduce([r[start:end] for r in rows])
        print(name,len(piv),'pivots;',len(kernel),'kernel vectors',flush=True)
        ranks.append(len(piv))
        if name=='partial':
            vectors=[[x if x<P//2 else x-P for x in v] for v in kernel]
    assert ranks==[84,75,24,183]
    assert len(vectors)==21 and max(abs(x) for v in vectors for x in v)==2
    # A lifted modular null vector is only a candidate. Verify every image
    # as a rational function in characteristic zero before counting dimensions.
    here=Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        base=Path(tmp)
        exe=base/'laurent'
        zero=base/'zero'
        for binary,source in ((exe,'kkkl_laurent_cert.cc'),(zero,'kkkl_binomial_zero.cc')):
            run(['g++','-O3',here/source,'-lgmpxx','-lgmp','-o',binary],check=True)
        support=[]
        nzero=0
        for v in vectors:
            terms={sig:w for sig,w in linear_combination(partial,v).items() if w}
            assert all(sig[0]==1 for sig in terms)
            poly=candidate(terms,exe) if terms else {}
            if poly:
                certify(terms,poly,exe,base/'positive.dat')
                image=(len(poly),min(k for i,j,k in poly),max(k for i,j,k in poly),
                       poly.get((0,0,-1),0),poly.get((-1,-1,-2),0))
                support.append(image)
                print('Laurent generator', image,flush=True)
            else:
                if terms:
                    with (base/'zero.dat').open('w') as out:emit(terms,out)
                    with (base/'zero.dat').open() as inp:run([zero],stdin=inp,check=True)
                nzero+=1
        assert nzero==19
        assert sorted(support)==[(1613,-1,12,-4,0),(3699,-2,14,61,-6)]
        print('19 zero identities and two Laurent identities verified',flush=True)


if __name__=='__main__':
    audit()
