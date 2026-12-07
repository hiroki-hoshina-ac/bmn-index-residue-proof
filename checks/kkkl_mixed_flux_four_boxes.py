"""KKKL arXiv:1307.7660 (2.78)-(2.80),(3.69): two equal nonzero-flux sectors.
Exact rational arithmetic; holonomy polynomial coefficients are in ascending order.
No target coefficients or BM data enter the integration.
"""
from collections import Counter
from itertools import product
from fractions import Fraction as Q
from functools import lru_cache
from math import prod

def inv(a):
    return 1/Q(a)


def mul(f,g):
    out = [0]*(len(f)+len(g)-1)
    for i,a in enumerate(f):
        for j,b in enumerate(g):
            out[i+j] += a*b
    return out


def linear(f,a,b):
    return [(a*x+b*y) for x,y in zip(f+[0],[0]+f)]


def at(f,x):
    val = 0
    for a in reversed(f):
        val = (val*x+a)
    return val


def divide(f, root):
    """Divide by (z-root) after checking the remainder vanishes."""
    q = [0]*(len(f)-1)
    carry = f[-1]
    for i in range(len(f)-2,-1,-1):
        q[i] = carry
        carry = (f[i]+root*carry)
    assert carry == 0
    return q


@lru_cache(None)
def partitions(n, largest=4):
    if n == 0:
        return ((),)
    return tuple((i,)+p for i in range(1,min(n,largest)+1)
                 for p in partitions(n-i,i))


def box_data(diagrams,t1,t2):
    for i,shape in enumerate(diagrams):
        for j,other in enumerate(diagrams):
            for r,width in enumerate(shape):
                for c in range(width):
                    arm = width-c-1
                    L = sum(w>c for w in other)-r
                    yield i,j,t1**(-arm)*t2**L


def local_terms(n,s,t1,t2,m,rank):
    """Each term is a polynomial divided by a product of monic linear factors."""
    A,B,C = m*s*s,s*inv(m),s**3
    for sizes in product(range(n+1),repeat=rank):
        if sum(sizes)!=n:
            continue
        for diagrams in product(*(partitions(k) for k in sizes)):
            numerator,roots,scale = [1],Counter(),s**n
            for i,j,v in box_data(diagrams,t1,t2):
                if i==j:
                    scale = scale*(1-A*v)*(1-B*v)*inv((1-v)*(1-C*v))
                elif i<j:  # V=v*z
                    numerator = linear(linear(numerator,1,-A*v),1,-B*v)
                    roots.update((inv(v),inv(C*v)))
                    scale = scale*inv(C*v*v)
                else:      # V=v/z
                    numerator = linear(linear(numerator,-A*v,1),-B*v,1)
                    roots.update((v,C*v))
            yield [a*scale for a in numerator],roots


def local(n,s,t1,t2,m,rank):
    terms = list(local_terms(n,s,t1,t2,m,rank))
    common = Counter()
    for _,roots in terms:
        common |= roots
    total = [0]*(sum(common.values())+1)
    for numerator,roots in terms:
        for r in (common-roots).elements():
            numerator = linear(numerator,-r,1)
        for i,v in enumerate(numerator):
            total[i] = (total[i]+v)
    for r in list(common):
        while common[r] and at(total,r)==0:
            total=divide(total,r)
            common[r]-=1
    return total,list((+common).elements())


def integrate(numerator,roots,inside):
    # Signed Weyl measure (z-1)^2 dz/(2 z^2), (3.59),(3.69).
    assert len(roots)==len(set(roots)), 'repeated uncancelled pole'
    denom0=prod(-r for r in roots)
    const=numerator[0]*inv(denom0)
    deriv=((numerator[1] if len(numerator)>1 else 0)*inv(denom0)
           + const*sum(inv(r) for r in roots))
    raw=deriv-2*const
    for r in roots:
        if r in inside:
            d=prod(r-v for v in roots if v!=r)
            raw+=at(numerator,r)*(r-1)**2*inv(r*r*d)
    return raw*inv(2)


def sector(rots,m,degree, breakdown=None):
    """Return both equal-flux sectors, with relative vacuum factor 2*m.
    degree is k_SD, one below total d. All terms include local s_i**k_i.
    """
    abelian=[1]+[0]*degree
    tables=[]
    inside=set()
    outside=set()
    for i,s in enumerate(rots):
        t1=rots[(i+1)%3]*inv(s)
        t2=rots[(i+2)%3]*inv(s)
        assert t1*t2*s**3==1
        positive={t1**u*t2**v
                  for u in range(1,degree+1) for v in range(1,degree//u+1)}
        inside.update(positive)
        outside.update(inv(x) for x in positive)
        af=[]
        table=[]
        for n in range(degree+1):
            f,roots=local(n,s,t1,t2,m,1)
            assert not roots
            af.append(f[0])
            f,roots=local(n,s,t1,t2,m,2)
            allowed=positive|{inv(x) for x in positive}
            assert set(roots)<=allowed and len(roots)==len(set(roots))
            table.append((f,roots))
        abelian=mul(abelian,af)[:degree+1]
        tables.append(table)
    if inside & outside:
        raise ZeroDivisionError('collision across contour')
    value=0
    for k1,k2,k3 in product(range(degree+1),repeat=3):
        rest=degree-k1-k2-k3
        if rest<0:
            continue
        num,roots=[1],[]
        for i,k in enumerate((k1,k2,k3)):
            f,r=tables[i][k]
            num=mul(num,f)
            roots+=r
        term = abelian[rest]*integrate(num,roots,inside)
        value += term
        if breakdown is not None:
            breakdown[rest,k1,k2,k3]=2*m*term
    return 2*m*value



def mass_weights(degree, exponent):
    """Weights of [m^exponent] from the known finite power interval."""
    shift=2*degree-1
    nodes=range(1,4*degree+2)
    weights={}
    for m in nodes:
        basis=[Q(1)]
        for j in nodes:
            if j!=m:
                basis=linear(basis,-Q(j,m-j),Q(1,m-j))
        weights[m]=basis[shift+exponent]*Q(m)**shift
    return weights


def projected_allocations(rot,degree):
    weights=[mass_weights(degree,p) for p in (-1,-2)]
    out=[Counter(),Counter()]
    for m in weights[0]:
        terms={}
        sector(rot,Q(m),degree,terms)
        for sums,ws in zip(out,weights):
            for key,value in terms.items():
                sums[key]+=ws[m]*value
    return out


def published_two_box(rot,m):
    # (3.74),(3.75) plus (3.77), including the conjugate flux.
    s=sum(rot)
    v=sum(1/t for t in rot)
    one=m*s-v+1/m+m*m
    return (-4*m*one-4*m**3-4*m*m*s
            -2*m*(sum(t*t for t in rot)-v)
            +2*sum(t/u for i,t in enumerate(rot) for j,u in enumerate(rot) if i!=j)
            -2*s/m)


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument('a',type=Q,default=Q(2),nargs='?')
    parser.add_argument('b',type=Q,default=Q(7),nargs='?')
    args=parser.parse_args()
    rot=(args.a,args.b,1/(args.a*args.b))
    for mass in map(Q,(3,11,19)):
        assert sector(rot,mass,0)==-2*mass
        assert sector(rot,mass,2)==published_two_box(rot,mass)
    for power,buckets in zip((-1,-2),projected_allocations(rot,4)):
        print('mass exponent',power,'exact coefficient',sum(buckets.values()))
        if rot[:2]==(2,7):
            # 29879 divides a^4*b^5-1 and is coprime to all rotation fugacities.
            print('allocations with denominator divisible by 29879',
                  [key for key,v in buckets.items() if v.denominator%29879==0])
