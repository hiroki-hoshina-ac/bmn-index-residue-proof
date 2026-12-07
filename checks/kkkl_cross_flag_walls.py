"""Second holonomy poles on an anisotropic ray in the first patch.

Return the two-flag residues with their classical signs fixed by dz/z dw/w.
No character coefficients or angular weights are input.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod
from kkkl_rank_one_faces import diagrams
from kkkl_partial_flux_faces import local
from kkkl_flag_inventory import long_measure
from kkkl_partial_flux_faces import normalized_value, perturb


def patch_rows(rot,m,i,k,flux):
    for x in range(k+1):
        for y in range(k-x+1):
            for parts in product(diagrams(x),diagrams(y),diagrams(k-x-y)):
                yield (*local(rot,m,i,parts,flux),parts)


def fingerprint(rot,m,shapes,first,second,reduced,p,r):
    """Canonical product of monomials and oriented binomials (1-X^a).

    Prime valuations provide exact exponent tags for s1,s2,m over Q.
    Identical signatures imply an identity before numerical substitution.
    """
    from functools import lru_cache
    primes=(int(rot[0]),int(rot[1]),int(m))
    @lru_cache(maxsize=None)
    def exponents(x):
        assert x>0
        num,den=x.numerator,x.denominator
        idx=[]
        for prime in primes:
            power=0
            while num%prime==0:
                power+=1
                num//=prime
            while den%prime==0:
                power-=1
                den//=prime
            idx.append(power)
        assert num==den==1
        return tuple(idx)
    mono=[0,0,0]
    factors=Counter()
    sign=1
    def monomial(idx,n):
        for l in range(3):
            mono[l]+=idx[l]*n
    def binomial(x,n):
        nonlocal sign
        if not n:return
        idx=exponents(x)
        assert any(idx)
        if idx<(0,0,0):
            # (1-X^a)^n = (-1)^n X^(na) (1-X^(-a))^n.
            if n%2:sign=-sign
            monomial(idx,n)
            idx=tuple(-k for k in idx)
        factors[idx]+=n
    for i,parts in enumerate(shapes):
        s=rot[i]
        t,u=rot[(i+1)%3]/s,rot[(i+2)%3]/s
        for shape in parts:
            monomial(exponents(s),sum(shape))
            for row,width in enumerate(shape):
                for col in range(width):
                    point=t**(col+1-width)*u**(sum(v>col for v in shape)-row)
                    for c,n in ((m*s*s,1),(s/m,1),(Q(1),-1),(s**3,-1)):
                        binomial(c*point,n)
    for roots,value in ((first,p),(second,r/p),(reduced,r)):
        for q,n in roots.items():binomial(value/q,n)
    sig=(sign,tuple(mono),tuple(sorted((e,n) for e,n in factors.items() if n)))
    def evalmon(idx):return prod(Q(q)**k for q,k in zip(primes,idx))
    value=sign*evalmon(mono)*prod((1-evalmon(e))**n for e,n in sig[2])
    return sig,value


def flags(rot,m):
    rows=[[[*patch_rows(rot,m,i,k,(2,0,-2))] for k in range(6)] for i in range(3)]
    results=defaultdict(list)
    near=perturb(rot,m)[2]
    distant=long_measure(rot,m)
    for a in range(6):
        for b in range(6-a):
            for terms in product(rows[0][a],rows[1][b],rows[2][5-a-b]):
                for axis in (0,1):
                    found=[(i,p) for i,(_,_,w,_) in enumerate(terms) for p,v in w[axis].items() if v]
                    for i,p in found:
                        assert p==rot[i]**-4
                        roots=[near.copy(),near.copy(),distant.copy()]
                        for _,fs,_,_ in terms:
                            for dst,f in zip(roots,fs):dst.update(f)
                        first,second,long=roots[axis],roots[1-axis],roots[2]
                        assert first.pop(p)==-1
                        for r,order in long.items():
                            owners=[j for j,(_,fs,_,_) in enumerate(terms) if fs[2][r]<0]
                            if not owners or order>=0 or order+second[r/p]>=0: continue
                            j,=owners
                            assert order==-1 and not second[r/p]
                            reduced={q:v for q,v in long.items() if q!=r}
                            amp=prod(term[0] for term in terms)*normalized_value(first,p)
                            amp*=normalized_value(reduced,r)*normalized_value(second,r/p)
                            if i!=j:
                                assert r==rot[j]**7 and r/p==rot[i]**4*rot[j]**7
                            shapes=tuple(row[3] for row in terms)
                            signature,replay=fingerprint(rot,m,shapes,first,second,reduced,p,r)
                            assert replay==amp and amp
                            results[i,j].append((axis,r/p,amp,shapes,signature))
    return results


def audit(a,b,m):
    rot=(Q(a),Q(b),Q(1,a*b))
    data=flags(rot,Q(m))
    assert sum(map(len,data.values()))==18
    for (i,j),rows in sorted(data.items()):
        assert len(rows)==2
        if i==j: continue
        assert {row[0] for row in rows}=={0,1}
        v,w=rows
        assert v[4]==w[4] and v[2]==w[2]!=0
        print(i,j,'two equal nonzero signatures','cross sum',float(v[2]+w[2]))
    return data


if __name__=='__main__':
    for a,b,m in [(2,7,19),(3,5,23)]:
        print('torus/mass',a,b,m,flush=True)
        audit(a,b,m)
