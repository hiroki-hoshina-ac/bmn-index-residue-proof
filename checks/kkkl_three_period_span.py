"""Bound the Laurent-polynomial subspace of 87 constant-weight vacuum periods.

Formal product coefficients give an exact upper bound on the rank of the
rational functions. Their nonzero mass principal parts modulo a prime give a
lower bound. Equality proves that all mass-regular combinations vanish.
"""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from math import comb
import sympy as sp
from kkkl_all_rotation_periods import summarize
from kkkl_binomial_identity import emit
from kkkl_mixed_period_relations import ordered_period_products
from kkkl_cross_flag_walls import flags
from kkkl_triple_flag_jets import family

P=2**61-1
def mod(x):
    f=Q(x)
    return f.numerator*pow(f.denominator,-1,P)%P

def binom(n,k):
    return comb(n,k) if n>=0 else (-1)**k*comb(k-n-1,k)

def components(sig,rot):
    sign,(a,b,k),bins=sig
    c=mod(sign*rot[0]**a*rot[1]**b)
    roots=Counter({Q(0):k})
    for (a,b,k),n in bins:
        t=rot[0]**a*rot[1]**b
        if k==0:
            c=c*pow(mod(1-t),n,P)%P
        elif k==1:
            c=c*pow(mod(-t),n,P)%P
            roots[1/t]+=n
        else:
            assert k==-1
            roots[t]+=n
            roots[Q(0)]-=n
    return c,{r:n for r,n in roots.items() if n}

def principal(sig,rot):
    c,roots=components(sig,rot)
    vals={r:mod(r) for r in roots}
    assert len(set(vals.values()))==len(vals)
    out={}
    for root,K in roots.items():
        if not root or K>=0:continue
        size=-K
        f=[c]+[0]*(size-1)
        for r,v in roots.items():
            if r==root:continue
            d=(vals[root]-vals[r])%P
            coeff=[binom(v,l)*pow(d,v-l,P)%P for l in range(size)]
            f=[sum(coeff[j]*f[i-j] for j in range(i+1))%P for i in range(size)]
        for l,value in enumerate(f):
            out[root,size-l]=value
    return out


def rank_mod(rows):
    basis={}
    for row in rows:
        row=[e%P for e in row]
        for i in range(len(row)):
            n=row[i]
            if not n:continue
            if i not in basis:
                inv=pow(n,-1,P)
                basis[i]=[v*inv%P for v in row]
                break
            row=[(v-n*w)%P for v,w in zip(row,basis[i])]
    return len(basis)


def columns(rot):
    _,support=summarize(rot,19,5)
    def decode(tag):
        return rot[0]**tag[0]*rot[1]**tag[1]
    points={(decode(z),decode(w)) for z,w in support}
    points.update(p for p,l in family(rot,5).items() if l[0]=='diag')
    points=sorted(points)
    labels={p:p for p in points}
    sums,_=ordered_period_products(rot,Q(19),labels)
    reverse,_=ordered_period_products(rot,Q(19),labels,axis=1)
    # Swap of the two short roots must also hold before specialization.
    differences=[]
    for z,w in points:
        diff=sums[z,w].copy()
        diff.subtract(reverse[w,z])
        if any(diff.values()):
            differences.append({k:c for k,c in diff.items() if c})
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=root/'zero'
        run(['g++','-O3',Path(__file__).with_name('kkkl_binomial_zero.cc'),
             '-lgmpxx','-lgmp','-o',exe],check=True)
        cases=root/'cases'
        with cases.open('w') as out:
            for diff in differences:
                emit(diff,out)
        with cases.open() as inp:
            run([exe],stdin=inp,check=True)
    print('axis exchange, 81 identities;',len(differences),'cleared numerators',flush=True)
    cols=[sums[p] for p in points]
    for (i,j),terms in flags(rot,Q(19)).items():
        if i==j:continue
        sig=terms[0][4]
        cols.append(Counter({(1,*sig[1:]):sig[0]}))
    return cols


def audit(cols,rot):
    keys=sorted({k for c in cols for k,v in c.items() if v})
    polecols=[Counter() for _ in cols]
    S=[]
    for k in keys:
        row=[c.get(k,0) for c in cols]
        S.append([int(2*z) for z in row])
        assert all(Q(2*z).denominator==1 for z in row)
        po=principal(k,rot)
        for i,z in enumerate(row):
            if z:
                for key,v in po.items():
                    polecols[i][key]=(polecols[i][key]+mod(z)*v)%P
    keys=sorted(set.union(*(set(c) for c in polecols)))
    distinct={r for r,k in keys}
    assert len({mod(r) for r in distinct})==len(distinct)
    ranks=rank_mod([[c[key] for c in polecols] for key in keys])
    rankexact=sp.polys.matrices.DomainMatrix.from_Matrix(sp.Matrix(S)).rank()
    print('rot',rot,'columns',len(cols),'product keys',len(S),'formal rank',rankexact,'mass rows',len(keys),'mass rank mod',ranks,flush=True)
    assert (len(cols),len(S),rankexact,ranks)==(87,2517,72,72)
    return len(keys)


if __name__=='__main__':
    rot=(Q(2),Q(7),Q(1,14))
    cols=columns(rot)
    assert audit(cols,rot)==213
    audit(cols,(Q(3),Q(5),Q(1,15)))
