"""All-height coefficient test at bounded total rotation degree on the original torus."""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations_with_replacement, permutations
from math import prod

from check_height_haar_series import Series, character, partitions


@cache
def rank_polynomial(left,right):
    """Grand canonical Haar moment after multiplying by the empty-sector factor 1-v."""
    if sum(left)!=sum(right):
        return {}
    p=Counter()
    for shape in partitions(sum(left)):
        p[len(shape)]+=character(shape,left)*character(shape,right)
    return {n:v for n,v in p.items() if v}


def log_series(regular,order):
    # t Z' = Z (t log Z)' avoids raising a dense multivariate series to powers.
    # Encode each rank exponent as one base-(order+1) digit. At total
    # degree d, each exponent is at most d, so convolution cannot carry.
    base = order + 1
    by_degree=[{} for _ in range(order+1)]
    width = 0
    for (d,*ns),v in regular.items():
        assert v.denominator == 1 and all(0 <= n <= d for n in ns)
        width = len(ns)
        key = sum(n * base**i for i,n in enumerate(ns))
        by_degree[d][key]=int(v)
    derivative=[{}]
    log={}
    for d in range(1,order+1):
        row=Counter({n:d*v for n,v in by_degree[d].items()})
        for i in range(1,d):
            for n,x in derivative[i].items():
                for m,y in by_degree[d-i].items():
                    row[n+m]-=x*y
        derivative.append({n:v for n,v in row.items() if v})
        for key,v in derivative[-1].items():
            digits = tuple(key // base**i % base for i in range(width))
            log[d,*digits]=F(v,d)
    return log


def connected_window(series,heights):
    pairs=sorted(permutations(range(len(heights)),2),key=lambda pair: (min(pair),max(pair),pair))
    left=[() for _ in heights]
    right=left.copy()
    regular=Counter()
    @cache
    def one(a,l,r):
        rows=Counter()
        for marks,poly in series.markings(heights[a],heights[a]):
            ranks=rank_polynomial(tuple(sorted(l+marks)),tuple(sorted(r+marks)))
            for n,w in ranks.items():
                for d,v in poly.items():
                    rows[d,n]+=v*w
        assert all(x.denominator==1 for x in rows.values())
        return {key:int(x) for key,x in rows.items() if x}
    def insert(a,poly,exps):
        if a==len(heights):
            for d,v in poly.items():
                if d:
                    regular[d,*exps]+=v
            return
        rows=one(a,tuple(sorted(left[a])),tuple(sorted(right[a])))
        rank_groups={}
        for (d,n),v in rows.items():
            rank_groups.setdefault(n,{})[d]=v
        for n,row in rank_groups.items():
            nxt=series.multiply(poly,row)
            if nxt:
                insert(a+1,nxt,exps+(n,))
    def cross(j,poly):
        # A net unit out of a prefix must come back from above (cost 1);
        # a missing unit must travel upwards (cost 2) on each remaining cut.
        balance = 0
        repair = 0
        for l,r in zip(left[:-1],right[:-1]):
            balance += sum(l)-sum(r)
            repair += max(balance,-2*balance)
        if min(poly)+repair>series.d:
            return
        if j<len(pairs):
            # Earlier heights have no remaining incident pair.
            finished=min(pairs[j])
            if any(sum(left[i])!=sum(right[i]) for i in range(finished)):
                return
        if j==len(pairs):
            if all(sum(l)==sum(r) for l,r in zip(left,right)):
                insert(0,poly,())
            return
        a,b=pairs[j]
        for marks,weight in series.markings(heights[a],heights[b]):
            if min(poly)+min(weight)>series.d:
                continue
            l0,r0=left[a],right[b]
            left[a],right[b]=l0+marks,r0+marks
            cross(j+1,series.multiply(poly,weight))
            left[a],right[b]=l0,r0
    cross(0,{0:1})
    out=log_series({key:x for key,x in regular.items() if x},series.d)
    assert all(sum(idx[1:])<=idx[0] for idx,x in out.items() if x)
    return {idx:x for idx,x in out.items() if x and idx[1] and idx[-1]}


def binomial_product(indices):
    p=Counter({0:1})
    for k in indices:
        p.subtract({a+k:x for a,x in list(p.items())})
    return {a:x for a,x in p.items() if x}


def audit(rot,degree):
    series=Series(rot,degree)
    maxspan=degree//3
    factors={s:binomial_product(k for k in range(1,degree+1) if k!=s)
             for s in range(degree+1)}
    actual=Counter()
    for span in range(maxspan+1):
        # In a connected contribution the balanced flow pays at least 3 per
        # cut. A term detecting the lower boundary costs an extra 3*h.
        tail = maxspan + 1 - span
        for h in range(1,tail+1):
            heights=tuple(range(h,h+span+1))
            for idx,coeff in connected_window(series,heights).items():
                d, *ns=idx
                k=sum(a*n for a,n in zip(heights,ns))
                step=sum(ns) if h==tail else 0
                for shift,mult in factors[step].items():
                    actual[d,k+shift]+=coeff*mult
    expected=Counter()
    for r in range(1,degree+1):
        # D_1(t^r)=prod(1-t_i^r t_j^r)/[(1-kappa^r)prod(1-t_i^r)].
        a,b,c=(x**r for x in rot)
        p={0:1}
        for v in (a*b,a*c,b*c):
            p=series.multiply(p,{0:1,2*r:-v})
        for v,shift in ((a,r),(b,r),(c,r),(a*b*c,3*r)):
            p=series.multiply(p,{j*shift:v**j for j in range(degree//shift+1)})
        for d,v in p.items():
            if d:
                for k,mult in factors[r].items():
                    expected[d,k+r]+=F(v*mult,r)
    assert {k:v for k,v in actual.items() if v}=={k:v for k,v in expected.items() if v},rot
    return len([1 for x in actual.values() if x])


def symmetric_grid(degree):
    """Build full-rank evaluation matrices in the elementary symmetric basis."""
    prime = 1_000_000_007
    powers = [[(d-2*j-3*k,j,k) for k in range(d//3+1)
               for j in range((d-3*k)//2+1)] for d in range(degree+1)]
    bases = [{} for _ in powers]
    points = []
    for a,b in combinations_with_replacement(range(1,degree+3),2):
        improved = False
        e = (1+a+b,a+b+a*b,a*b)
        for monomials,basis in zip(powers,bases):
            if len(basis)==len(monomials):
                continue
            row = [prod(pow(x,n,prime) for x,n in zip(e,mon))%prime for mon in monomials]
            for col in sorted(basis):
                if row[col]:
                    row = [(x-row[col]*y)%prime for x,y in zip(row,basis[col])]
            col = next((i for i,x in enumerate(row) if x),None)
            if col is not None:
                basis[col]=[x*pow(row[col],-1,prime)%prime for x in row]
                improved=True
        if improved:
            points.append((a,b,1))
        if all(len(p)==len(b) for p,b in zip(powers,bases)):
            return points
    raise AssertionError('insufficient independent rotation directions')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--order',type=int,default=6)
    grid=parser.add_mutually_exclusive_group()
    grid.add_argument('--grid',action='store_true')
    grid.add_argument('--symmetric-grid',action='store_true')
    grid.add_argument('--direction',type=int,nargs=3,metavar=('A','B','C'),
                      help='Evaluate a single rotation direction, for a partial certificate.')
    grid.add_argument('--face-grid',action='store_true',
                      help='Use divisibility by (t1*t2*t3)^2 from the Hall-Littlewood calculation.')
    args=parser.parse_args()
    # Each homogeneous coefficient is a polynomial of total degree <= D in
    # a,b at (q,z,w)=(a*t,b*t,t); this triangular grid is unisolvent.
    pts=[(a,b,1) for a in range(1,args.order+2)
         for b in range(1,args.order+3-a)] if args.grid else [(2,3,5)]
    if args.symmetric_grid:
        pts=symmetric_grid(args.order)
    if args.face_grid:
        # After removing kappa^2, each homogeneous difference has degree <= D-6.
        pts=symmetric_grid(max(0,args.order-6))
    if args.direction:
        pts=[tuple(args.direction)]
    for rot in pts:
        terms=audit(rot,args.order)
        print(rot,'order',args.order,'all heights; nonzero numerator coefficients',terms,flush=True)
