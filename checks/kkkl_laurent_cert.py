"""Recover a Laurent candidate by one exact integer formal-series substitution."""
from collections import Counter
from fractions import Fraction as Q
from math import lcm
from itertools import product

def bounds(terms):
    out=[]
    for j in range(3):
        lo=min(m[j]+sum(min(b[j],0)*n for b,n in fs) for (_,m,fs),w in terms.items() if w)
        hi=max(m[j]+sum(max(b[j],0)*n for b,n in fs) for (_,m,fs),w in terms.items() if w)
        out.append((lo,hi))
    return out

def candidate(terms, exe):
    limits=bounds(terms)
    width=[hi-lo+1 for lo,hi in limits]
    stride=(1,width[0],width[0]*width[1])
    dot=lambda e:sum(a*b for a,b in zip(e,stride))
    end=dot([hi for lo,hi in limits])
    scale=lcm(*(Q(w).denominator for w in terms.values()))
    from subprocess import run
    from pathlib import Path
    rows=[]
    for (sg,m,f),wt in terms.items():
        if not wt:continue
        e=dot(m);c=int(sg*wt*scale);fac=Counter()
        for k,n in f:
            v=dot(k);assert v
            if v<0:
                e+=n*v
                if n%2:c=-c
                v=-v
            fac[v]+=n
        rows.append((c,e,fac))
    start=min(min(e for c,e,fac in rows),dot([lo for lo,hi in limits]))
    buf=[f'{start} {end}']
    for c,e,fac in rows:
        buf.append(' '.join(map(str,[c,e,len(fac),*(a for pair in fac.items() for a in pair)])))
    s=run([exe,"recover"],input='\n'.join(buf),text=True,capture_output=True,check=True).stdout
    mapped={int(k):Q(int(v),scale) for k,v in (ln.split() for ln in s.splitlines())}
    result={}
    for e in product(*(range(lo,hi+1) for lo,hi in limits)):
        c=mapped.pop(dot(e),0)
        if c:result[e]=c
    assert not mapped
    return result

"""Exact Laurent identity certificate using a shared denominator on the polynomial side."""
from math import lcm
from fractions import Fraction as Q
from kkkl_binomial_identity import boxes
from collections import Counter
from pathlib import Path
from subprocess import run

def certify(terms, polynomial, exe, path, verbose=True):
    entries=[(s*w,m,dict(fs)) for (s,m,fs),w in terms.items() if w]
    scale=lcm(*(Q(a).denominator for a,m,f in entries),*(Q(w).denominator for w in polynomial.values()))
    keys={k for a,m,f in entries for k in f}
    denominator={k:-min([0]+[f.get(k,0) for a,m,f in entries]) for k in keys}
    den={k:n for k,n in denominator.items() if n}
    rows=[(m,{k:f.get(k,0)+n for k,n in denominator.items() if f.get(k,0)+n},int(w*scale)) for w,m,f in entries]
    lo,hi=boxes(rows)
    if polynomial:
        for i in range(3):
            lo[i]=min(lo[i],min(e[i] for e in polynomial)+sum(min(0,k[i])*n for k,n in den.items()))
            hi[i]=max(hi[i],max(e[i] for e in polynomial)+sum(max(0,k[i])*n for k,n in den.items()))
    bits=(sum(abs(c)*(1<<sum(f.values())) for m,f,c in rows)+
          sum(abs(int(c*scale)) for c in polynomial.values())*(1<<sum(den.values()))).bit_length()+1
    width=[b-a+1 for a,b in zip(lo,hi)]
    stride=(1,width[0],width[0]*width[1])
    dot=lambda m:sum(a*b for a,b in zip(m,stride))
    def factor_data(f):
        shift=0; sign=1; exps=[]
        for k,n in f.items():
            e=dot(k)
            if e<0:
                shift+=n*e;sign*=(-1)**n;e=-e
            exps += [e*bits]*n
        return shift,sign,sorted(exps)
    with path.open('w') as out:
        print(len(rows),file=out)
        for m,f,c in rows:
            off,sg,ee=factor_data(f)
            exponent=(dot(m)-dot(lo)+off)*bits;assert exponent>=0
            print(c*sg,exponent,len(ee),*ee,file=out)
        off,sg,ee=factor_data(den)
        print(len(polynomial),len(ee),*ee,file=out)
        for e,c in sorted(polynomial.items(),key=lambda kv:-dot(kv[0])):
            shift=(dot(e)-dot(lo)+off)*bits
            assert shift>=0
            print(int(c*scale)*sg,shift,file=out)
    if verbose:print('numerator box',width,'digit bits',bits,flush=True)
    with path.open() as inp:run([exe,"certify"],stdin=inp,check=True)

