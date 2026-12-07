from collections import Counter
from itertools import combinations
from math import factorial,prod
from fractions import Fraction
from check_height_haar_series import Series


def direct(shape,rot,order):
    """Constant term by multiplying binomials, without traces or character identities."""
    rank=len(shape)
    zero=(0,)*rank
    kappa=prod(rot)
    result={(0,zero):1}
    def factor(degree,exponent,value,sign):
        nonlocal result
        if degree>order:
            return
        updated=Counter(result)
        for (d,p),v in result.items():
            if sign==1:
                if d+degree<=order:
                    updated[d+degree,tuple(x+y for x,y in zip(p,exponent))]-=v*value
            else:
                assert degree>0
                for k in range(1,(order-d)//degree+1):
                    updated[d+k*degree,tuple(x+k*y for x,y in zip(p,exponent))]+=v*value**k
        result={key:x for key,x in updated.items() if x}
    for i,a in enumerate(shape):
        for j,b in enumerate(shape):
            charge=tuple(int(k==i)-int(k==j) for k in range(rank))
            for ell in range(min(a,b)):
                offset=max(b-a,0)+ell
                for size in range(4):
                    for subset in combinations(rot,size):
                        if i==j and not ell and not size:
                            continue
                        factor(3*offset+a-b+size,charge,kappa**offset*prod(subset),(-1)**size)
    symmetry=prod(factorial(count) for count in Counter(shape).values())
    return {d:Fraction(v,symmetry) for (d,p),v in result.items() if p==zero}

def audit(shapes, order):
    rot = (2,3,5)
    series = Series(rot,order)
    for shape in shapes:
        check = direct(shape,rot,order)
        got = series.sector(shape)
        assert all(check.get(d,0)==got[d] for d in range(order+1)),shape
        print(shape,order,got[order],flush=True)


if __name__=='__main__':
    audit(((1,),(2,),(1,1),(1,2),(2,2),(1,1,2),(1,2,3),(2,2,2),(3,3,4)),8)
    audit(((1,1,1,1),(1,1,2,2),(1,2,3,4)),11)
