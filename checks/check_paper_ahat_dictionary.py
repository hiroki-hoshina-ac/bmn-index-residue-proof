"""Exact checks of Appendix A.5; finite tests, not an all-K proof."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import prod
import json

def shapes(n):
    out={frozenset()}
    for _ in range(n):
        nxt=set()
        for pi in out:
            candidates={(0,0,0)}
            for b in pi:
                for i in range(3):
                    c=list(b);c[i]+=1;candidates.add(tuple(c))
            for b in candidates-pi:
                if all(tuple(b[j]-(j==i) for j in range(3)) in pi
                       for i in range(3) if b[i]):
                    nxt.add(pi|{b})
        out=nxt
    return out

def char(pi):
    v=[tuple(-i for i in b) for b in pi];c=Counter(v)
    for a in v:c[tuple(1-i for i in a)]-=1
    for a in v:
        for b in v:
            for e in product((0,1),repeat=3):
                c[tuple(a[i]-b[i]+e[i] for i in range(3))]-=(-1)**sum(e)
    return {e:n for e,n in c.items() if n}

def test():
    rows=[]
    for den in [(2,3,5),(3,4,7)]:
        roots=tuple(F(1,d) for d in den);t=tuple(x*x for x in roots);s=prod(roots)
        mon=lambda e:prod(x**i for x,i in zip(t,e))
        for k in range(1,9):
            pis=shapes(k)
            for pi in pis:
                c=char(pi);assert (0,0,0) not in c and sum(c.values())==0
                determinant=tuple(sum(e[i]*m for e,m in c.items()) for i in range(3))
                assert determinant==tuple(-k-2*sum(b[i] for b in pi) for i in range(3))
                detv=prod(mon(tuple(-i for i in b)) for b in pi)
                regular=s**(-k)*detv*prod((1-mon(e))**(-m) for e,m in c.items())
                inverted=s**k/detv*prod((1-1/mon(e))**(-m) for e,m in c.items())
                ahat=prod((prod(x**i for x,i in zip(roots,e))-prod(x**(-i) for x,i in zip(roots,e)))**(-m) for e,m in c.items())
                assert regular==inverted==ahat
                if k==1:
                    P=prod(1-t[i]*t[j] for i in range(3) for j in range(i+1,3))/prod(1-x for x in t)
                    assert ahat==P/s and -s*ahat==-P
                    assert s*ahat!=-P  # negative control: omit (-1)^K
                    assert ahat*detv/s**k!=ahat # omit canonical square root
            rows.append({'denominators':den,'K':k,'plane_partitions':len(pis),'three_forms_equal':True})
    print(json.dumps({'status':'PASS','rows':rows,'negative_controls':'one-box sign and canonical square root rejected'},indent=2))
if __name__=='__main__':test()
