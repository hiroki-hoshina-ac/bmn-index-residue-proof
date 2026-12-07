"""Exact connected windows with one arbitrary rotation and two small rotations."""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import permutations, zip_longest
from math import prod
from check_height_connected_windows import binomial_product
from check_height_haar_series import Series, partitions


class OneRotation(Series):
    @cache
    def phi(self, n):
        q = self.rot[0]
        return prod(1-q**j for j in range(1,n+1))

    @cache
    def vertical(self, lam, degree):
        """Coefficients of e_degree P_lam by the vertical-strip Pieri rule."""
        out = {}
        for mu in partitions(sum(lam)+degree):
            if any(y-x not in (0,1) for x,y in zip_longest(lam,mu,fillvalue=0)):
                continue
            value = 1
            for j,m in Counter(mu).items():
                change = sum(i>=j for i in mu) - sum(i>=j for i in lam)
                value *= Q(self.phi(m),self.phi(change)*self.phi(m-change))
            out[mu] = value
        return out

    @cache
    def power(self, lam, k):
        """Newton's formula for p_k P_lam in the same basis."""
        out = Counter({mu:(-1)**(k-1)*k*v for mu,v in self.vertical(lam,k).items()})
        for j in range(1,k):
            for nu,weight in self.vertical(lam,j).items():
                for mu,value in self.power(nu,k-j).items():
                    out[mu] += (-1)**(j-1)*weight*value
        return dict(out)

    @cache
    def coordinates(self, cycles):
        if not cycles:
            return {():1}
        out = Counter()
        for lam,w in self.coordinates(cycles[:-1]).items():
            for mu,v in self.power(lam,cycles[-1]).items():
                out[mu] += w*v
        return dict(out)

    @cache
    def rank_moment(self, left, right):
        out = Counter()
        a,b = self.coordinates(left),self.coordinates(right)
        for mu in a.keys() & b.keys():
            norm = prod(self.phi(m) for m in Counter(mu).values())
            out[len(mu)] += Q(a[mu]*b[mu],norm)
        return {n:v for n,v in out.items() if v}

    @cache
    def edge(self, a,b,k):
        q,t,r = (z**k for z in self.rot)
        out = Counter({0:Q((1-q)*int(a==b),k)})
        for j in range(min(a,b)):
            shift = max(0,b-a)+j
            start = k*(a-b+2*shift)
            pref = -Q((1-q)*(q*t*r)**shift,k)
            for inc,val in ((0,1),(k,-t-r),(2*k,t*r)):
                if start+inc<=self.d:
                    out[start+inc] += pref*val
        assert out[0]==0
        return {d:v for d,v in out.items() if v}

    def window(self, heights):
        """Finite logarithm keeping the two endpoints of its support."""
        width = len(heights)
        pairs = sorted(permutations(range(width),2),
                       key=lambda pair: (min(pair),max(pair),pair))
        rows = Counter()
        @cache
        def diagonal(i,left,right):
            out = Counter()
            for cycles,poly in self.markings(heights[i],heights[i]):
                moment = self.rank_moment(tuple(sorted(left+cycles)),
                                          tuple(sorted(right+cycles)))
                for rank,w in moment.items():
                    for d,v in poly.items():
                        out[d,rank] += v*w
            return [(d,rank,v) for (d,rank),v in out.items() if v]

        def add(idx, left, right, polynomial):
            finished = min(pairs[idx]) if idx<len(pairs) else width
            if any(sum(left[i])!=sum(right[i]) for i in range(finished)):
                return
            balance = repair = 0
            for l,r in zip(left[:-1],right[:-1]):
                balance += sum(l)-sum(r)
                repair += abs(balance)
            if min(polynomial)+repair>self.d:
                return
            if idx==len(pairs):
                def insert(i,ranks,d,v):
                    if i==width:
                        rows[d,ranks] += v
                        return
                    for shift,n,w in diagonal(i,left[i],right[i]):
                        if d+shift<=self.d:
                            insert(i+1,ranks+(n,),d+shift,v*w)
                for d,v in polynomial.items():
                    insert(0,(),d,v)
                return
            i,j = pairs[idx]
            for cyc,poly in self.markings(heights[i],heights[j]):
                if min(poly)+min(polynomial)>self.d:
                    continue
                new = self.multiply(polynomial,poly)
                if new:
                    l,r = left.copy(),right.copy()
                    l[i]+=cyc
                    r[j]+=cyc
                    add(idx+1,l,r,new)
        add(0,[()]*width,[()]*width,{0:1})
        assert rows.pop((0,(0,)*width))==1
        layer = dict(rows)
        log = Counter()
        for k in range(1,self.d+1):
            nxt = Counter()
            for (d,ns),v in layer.items():
                if ns[0] and ns[-1]:
                    log[d,ns] += Q((-1)**(k-1)*v,k)
                for (e,ms),w in rows.items():
                    if d+e<=self.d:
                        nxt[d+e,tuple(a+b for a,b in zip(ns,ms))] += v*w
            layer = nxt
        return {key:v for key,v in log.items() if v}


def audit(q,t,r,degree):
    series = OneRotation((q,t,r),degree)
    factors = [binomial_product(i for i in range(1,degree+1) if i!=s)
               for s in range(degree+1)]
    lhs,rhs = Counter(),Counter()
    for span in range(degree//2+1):
        # Conservative common tail for every span.
        tail = degree//2+1
        for h in range(1,tail+1):
            heights = tuple(range(h,h+span+1))
            for (d,ns),v in series.window(heights).items():
                n = sum(ns)
                assert 0<n<=d
                start = sum(a*b for a,b in zip(heights,ns))
                for shift,w in factors[n if h==tail else 0].items():
                    lhs[d,start+shift] += v*w
    for k in range(1,degree+1):
        a,b,c = q**k,t**k,r**k
        poly = {0:Q(1,1-a)}
        for shift,val in ((k,a*b),(k,a*c),(2*k,b*c)):
            poly = series.multiply(poly,{0:1,shift:-val})
        for shift,val in ((k,b),(k,c),(2*k,a*b*c)):
            poly = series.multiply(poly,{i*shift:val**i for i in range(degree//shift+1)})
        for d,v in poly.items():
            if d:
                for shift,w in factors[k].items():
                    rhs[d,k+shift] += Q(v*w,k)
    assert {key:v for key,v in lhs.items() if v}=={key:v for key,v in rhs.items() if v},(q,t,r)
    return sum(bool(v) for v in lhs.values())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--order',type=int,default=4)
    parser.add_argument('--q',type=int,nargs='+',default=[2])
    parser.add_argument('--direction',type=int,nargs=2,default=[1,1])
    args=parser.parse_args()
    for q in args.q:
        count=audit(q,*args.direction,args.order)
        print(q,*args.direction,args.order,count,flush=True)

