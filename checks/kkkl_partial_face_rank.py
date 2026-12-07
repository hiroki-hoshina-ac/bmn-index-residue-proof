"""Exact mass principal parts and Laurent image of D.1 partial-flux flags."""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import chain
import sympy as sp
from kkkl_partial_first_mass import audit
from kkkl_vacuum_mass_rank import X,one,poles
from collections import Counter


def rank(rot,columns):
    @lru_cache(None)
    def rational(signature):
        sign,(a,b,k),factors=signature
        scalar=sign*rot[0]**a*rot[1]**b
        num,den=one,one
        v=sp.Poly(X,X,domain=sp.QQ)
        for (a,b,l),n in factors:
            c=rot[0]**a*rot[1]**b
            if not l:
                scalar*=(1-c)**n
                continue
            if l<0:
                f=v**(-l)-one.mul_ground(c)
                k+=l*n
            else:
                f=one-(v**l).mul_ground(c)
            if n>0:num*=f**n
            else:den*=f**(-n)
        if k>=0:num*=v**k
        else:den*=v**(-k)
        return num.mul_ground(scalar),den
    maps=[]; unique=[]
    for c in columns:
        items=tuple(sorted((k,n) for k,n in c.items() if n))
        if items in unique:continue
        unique.append(items)
        parts=[(rational(k),n) for k,n in items]
        den=one
        for (_,d),_ in parts:den=den.lcm(d)
        num=sum(((p*den.exquo(d)).mul_ground(w) for (p,d),w in parts),one*0)
        g=num.gcd(den)
        num,den=num.exquo(g),den.exquo(g)
        roots=sp.polys.polytools.ground_roots(den)
        assert sum(roots.values())==den.degree()
        maps.append((num,den,poles(num,Counter(roots))))
    rows=sorted(set(chain.from_iterable(m.keys() for _,_,m in maps)))
    mp=sp.Matrix([[mapping.get(key,0) for _,_,mapping in maps] for key in rows])
    common=one
    for _,den,_ in maps:common=common.lcm(den)
    polys=[num*common.exquo(den) for num,den,_ in maps]
    total=sp.Matrix([[p.nth(i) for p in polys] for i in range(max(p.degree() for p in polys)+1)])
    mr,fr=(sp.polys.matrices.DomainMatrix.from_Matrix(mat).rank() for mat in (mp,total))
    print(rot,'distinct signatures',len(maps),'mass principal part rank',mr,'function rank',fr,
          'Laurent image dimension',fr-mr,flush=True)
    assert (len(maps),mr,fr)==(18,8,15)
    return mp,total


if __name__=='__main__':
    cols=audit(2,7,19,True)
    blocks=[rank((Q(a),Q(b)),cols) for a,b in ((2,7),(3,5),(5,11))]
    principal,full=(sp.Matrix.vstack(*ms) for ms in zip(*blocks))
    mr,fr=(sp.polys.matrices.DomainMatrix.from_Matrix(mat).rank() for mat in (principal,full))
    assert (mr,fr)==(8,15)
    print('common weights at three rotations: principal rank',mr,'full rank',fr,
          'Laurent image dimension',fr-mr)
