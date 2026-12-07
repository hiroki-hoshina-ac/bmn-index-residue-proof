"""Factor all 54 vacuum first residues into the degree-four face and one box.

Independent primes encode Laurent monomials in s1,s2,m,y injectively. Only
monomial exponent vectors, a sign, and binomial multiplicities are compared.
The sum over the extra color can then be reversed by a one-variable residue
identity, without any series fit or an assumed global integration cycle.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from math import prod

from kkkl_complete_vacuum_faces import first_faces
from kkkl_cross_flag_walls import fingerprint, patch_rows
from kkkl_flag_inventory import long_measure
from kkkl_moving_faces import tag
from kkkl_partial_flux_faces import normalized_value, perturb


class Binomials:
    def __init__(self, primes, sig=None):
        self.primes=primes
        self.sign=1
        self.mono=[0]*len(primes)
        self.factors=Counter()
        if sig is not None:
            sign,mono,factors=sig
            self.sign=sign
            self.mono[:len(mono)]=mono
            for key,n in factors:
                self.factors[key+(0,)*(len(primes)-len(key))]+=n

    def binomial(self, value, n):
        if not n:
            return
        powers=tag(value,self.primes)
        assert any(powers)
        if powers<(0,)*len(powers):
            self.sign*=(-1 if n%2 else 1)
            for i,k in enumerate(powers):
                self.mono[i]+=k*n
            powers=tuple(-k for k in powers)
        self.factors[powers]+=n

    def signature(self):
        return (self.sign,tuple(self.mono),
                tuple(sorted((p,n) for p,n in self.factors.items() if n)))

    def add_kernel(self, point, s, mass):
        for c,n in ((mass*s*s,1),(s/mass,1),(Q(1),-1),(s**3,-1)):
            self.binomial(point*c,n)


def face_product(primes, rot, mass, y, i, p, first, second, long, shapes):
    sig,_=fingerprint(rot,mass,shapes,first,{},{},p,p)
    expr=Binomials(primes,sig)
    expr.sign*=-1
    x=y*rot[i]**2
    for roots,value in ((second,x),(long,p*x)):
        for r,n in roots.items():
            expr.binomial(value/r,n)
    return expr


def four_box(primes, rot, mass, y, axis, i):
    row=next(t for t in patch_rows(rot,mass,i,4,(2,0,-2)) if t[3][axis]==(2,2))
    shapes=[((),(),()) for _ in rot]
    shapes[i]=row[3]
    roots=[f.copy() for f in (perturb(rot,mass)[2],perturb(rot,mass)[2],long_measure(rot,mass))]
    for dst,src in zip(roots,row[1]):
        dst.update(src)
    p=rot[i]**-4
    assert roots[axis].pop(p)==-1
    return face_product(primes,rot,mass,y,i,p,roots[axis],roots[1-axis],roots[2],shapes)


def effective(primes,base,rot,mass,y,axis,j):
    s=rot[j]
    colors=[y*(rot[k]/s)**2 for k in range(3) if k!=j]+[Q(1)]
    if axis:
        colors=[1/x for x in colors]
    terms=Counter()
    for a,x in enumerate(colors):
        term=Binomials(primes,base)
        for i,p in enumerate(tag(s,primes)):
            term.mono[i]+=p
        term.add_kernel(rot[(j+2)%3]/s,s,mass)
        for b,t in enumerate(colors):
            if a!=b:
                term.add_kernel(x/t,s,mass)
        terms[term.signature()]+=1
    return terms


def audit():
    primes=(2,7,19,17)
    rot=(Q(2),Q(7),Q(1,14))
    mass,y=map(Q,primes[2:])
    bases={(a,i):four_box(primes,rot,mass,y,a,i).signature()
           for a in range(2) for i in range(3)}
    assert len(set(bases.values()))==1
    terms=defaultdict(Counter)
    for a,i,p,f,g,h,shapes,scale in first_faces(rot,mass):
        expr=face_product(primes,rot,mass,y,i,p,f,g,h,shapes)
        j=next((j for j,parts in enumerate(shapes) if i!=j and any(parts)),i)
        terms[a,i,j][expr.signature()]+=1
    for a,i in bases:
        for j in range(3):
            assert terms[a,i,j]==effective(primes,bases[a,i],rot,mass,y,a,j)
    assert sum(sum(c.values()) for c in terms.values())==54
    print('common degree-four face: 6/6; fifth-degree factorization: 54/54 formal products')
    return bases[0,0]


if __name__=='__main__':
    audit()
