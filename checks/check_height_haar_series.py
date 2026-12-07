"""Expand the original unframed height integral using finite unitary moments."""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations
from math import factorial, prod
import argparse


@cache
def partitions(n, cap=None):
    if not n:
        return ((),)
    cap = n if cap is None else min(cap,n)
    return tuple((a,)+p for a in range(cap,0,-1) for p in partitions(n-a,a))


@cache
def character(shape, cycles):
    """Murnaghan--Nakayama by moving one occupied beta number."""
    if not cycles:
        return int(not any(shape))
    rank = len(shape)
    beta = tuple(shape[i]+rank-1-i for i in range(rank))
    total = 0
    for i,head in enumerate(beta):
        tail = head-cycles[0]
        if tail<0 or tail in beta:
            continue
        moved = sorted((*beta[:i],*beta[i+1:],tail),reverse=True)
        nxt = tuple(x-rank+1+j for j,x in enumerate(moved))
        sign = (-1)**sum(tail<x<head for x in beta)
        total += sign*character(tuple(x for x in nxt if x), cycles[1:])
    return total


@cache
def moment(rank,left,right):
    d = sum(left)
    if d != sum(right):
        return 0
    if rank >= d:
        return (prod(k**n*factorial(n) for k,n in Counter(left).items())
                if left == right else 0)
    return sum(character(s,left)*character(s,right) for s in partitions(d) if len(s)<=rank)


class Series:
    def __init__(self, rotations, order):
        self.rot = rotations
        self.d = order

    def multiply(self, a, b):
        return {k:s for k,s in self.raw_product(a,b).items() if s}

    def raw_product(self,a,b):
        c = Counter()
        for i,x in a.items():
            for j,y in b.items():
                if i+j<=self.d:
                    c[i+j]+=x*y
        return c

    @cache
    def edge(self, a, b, cycle):
        """PE letter for the rescaled radii, with the equal-height Haar removed."""
        c = Counter({0:F(int(a==b),cycle)})
        kappa = prod(self.rot)
        offset = max(b-a,0)
        for ell in range(min(a,b)):
            for count in range(4):
                for subset in combinations(self.rot,count):
                    degree = cycle*(a-b + 3*(offset+ell) + count)
                    if degree<=self.d:
                        coeff = (kappa**(offset+ell)*prod(subset))**cycle
                        c[degree] -= F((-1)**count*coeff,cycle)
        assert not c[0]
        return {k:v for k,v in c.items() if v}

    @cache
    def markings(self,a,b):
        # Expand exp(sum_r L_ab(t^r) p_r p_-r / r).
        terms = [((),{0:1})]
        for r in range(1,self.d+1):
            letter = self.edge(a,b,r)
            if not letter:
                continue
            old = terms[:]
            for cycles, poly in old:
                for n in range(1,self.d//min(letter)+1):
                    poly = {d:v/n for d,v in self.multiply(poly,letter).items()}
                    if not poly:
                        break
                    terms.append((cycles+(r,)*n,poly))
        return terms

    @cache
    def local(self,height,rank,left,right):
        result=Counter()
        for cycles,poly in self.markings(height,height):
            v=moment(rank,tuple(sorted(left+cycles)),tuple(sorted(right+cycles)))
            if v:
                result.update({d:w*v for d,w in poly.items()})
        return dict(result)

    def sector(self,shape):
        ranks=Counter(shape)
        heights=sorted(ranks)
        # Only unequal-height pairs with a nonconstant term need branching.
        pairs=[(a,b) for a,b in permutations(heights,2)
               if len(self.markings(a,b))>1]
        left={a:() for a in heights}
        right=left.copy()
        result=Counter()
        def expand(j,poly):
            if j==len(pairs):
                if any(sum(left[a])!=sum(right[a]) for a in heights):
                    return
                for a in heights:
                    poly=self.multiply(poly,self.local(a,ranks[a],tuple(sorted(left[a])),tuple(sorted(right[a]))))
                result.update(poly)
                return
            a,b=pairs[j]
            for cycles,weight in self.markings(a,b):
                if min(poly)+min(weight)>self.d:
                    continue
                l0,r0=left[a],right[b]
                left[a],right[b]=l0+cycles,r0+cycles
                expand(j+1,self.multiply(poly,weight))
                left[a],right[b]=l0,r0
        expand(0,{0:1})
        return result

    def target(self,limit):
        # Logarithmic derivative in total height of PE[D_1 u/(1-u)].
        @cache
        def scalar_letter(r):
            a,b,c=(x**r for x in self.rot)
            poly={0:1}
            for num in (a*b,a*c,b*c):
                poly=self.multiply(poly,{0:1,2*r:-num})
            for v,deg in ((a,r),(b,r),(c,r),(a*b*c,3*r)):
                poly=self.multiply(poly,{j*deg:v**j for j in range(self.d//deg+1)})
            return poly
        result=[{0:1}]
        for n in range(1,limit+1):
            row=Counter()
            for k in range(1,n+1):
                for r in range(1,k+1):
                    if k%r==0:
                        for j,x in self.multiply(result[n-k],scalar_letter(r)).items():
                            row[j]+=F(k*x,n*r)
            result.append(dict(row))
        return result


def audit(rot,order,limit):
    series=Series(tuple(rot),order)
    expected=series.target(limit)
    for n in range(1,limit+1):
        actual=Counter()
        for shape in partitions(n):
            actual.update(series.sector(shape))
        assert all(actual[k]==expected[n].get(k,0) for k in range(order+1)), (n,actual,expected[n])
        print(n,len(partitions(n)),actual[order],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rot',nargs=3,type=int,default=(2,3,5))
    parser.add_argument('--order',type=int,default=6)
    parser.add_argument('--limit',type=int,default=10)
    args=parser.parse_args()
    audit(args.rot,args.order,args.limit)
