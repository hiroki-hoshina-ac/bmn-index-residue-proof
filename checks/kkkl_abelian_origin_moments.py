"""Middle-colour covariance for the double origin of KKKL (3.70).

All power series use the total self-dual instanton counting variable.
The second oracle enumerates coloured patches (arm/leg products).
"""
from fractions import Fraction as Q
from itertools import product
from math import prod

from kkkl_rank_one_faces import diagrams


class Series:
    """Fixed-order power series with scalar coefficients."""
    def __init__(self, coeff):
        self.coeff = tuple(coeff)

    def constant(self, x):
        return Series((x,) + (0,) * (len(self.coeff)-1))

    def __add__(self, other):
        if not isinstance(other, Series):
            other = self.constant(other)
        return Series(a+b for a,b in zip(self.coeff, other.coeff))

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, Series):
            return Series(x*other for x in self.coeff)
        return Series(sum(self.coeff[i]*other.coeff[k-i] for i in range(k+1))
                      for k in range(len(self.coeff)))

    __rmul__ = __mul__

    def inverse_unit(self):
        assert self.coeff[0] == 1
        out = [1]
        for k in range(1,len(self.coeff)):
            out.append(-sum(self.coeff[i]*out[k-i] for i in range(1,k+1)))
        return Series(out)


def abelian(rot, m, patch, degree):
    s = rot[patch]
    t, u = rot[(patch+2)%3]/s, rot[(patch+1)%3]/s
    h, b, c = m*s*s, s/m, s**3
    rows = [[0]*(degree+1) for _ in range(4)]
    for k in range(degree+1):
        for shape in diagrams(k):
            scalar, trace, dual = s**k, 0, 0
            for i,width in enumerate(shape):
                for j in range(width):
                    v = t**(-i)*u**(-j)
                    trace += v
                    dual += 1/v
                    leg = sum(w>j for w in shape)-i-1
                    mon = u**(j+1-width)*t**(leg+1)
                    scalar *= (1-h*mon)*(1-b*mon)/((1-mon)*(1-c*mon))
            for dest,val in zip(rows,(1,trace,dual,trace*dual)):
                dest[k] += scalar*val
    partition, first, second, mixed = map(Series,rows)
    norm = partition.inverse_unit()
    mean, dual_mean = first*norm, second*norm
    cov = mixed*norm + mean*dual_mean*(-1)
    d, g = t*u, (1-t)*(1-u)
    slope = (1-h)*(1-b)/s
    root = mean + dual_mean*d + mean*dual_mean*(-g)
    connected = (dual_mean*(-g)+1)*(mean*(-g)+d)*cov
    return partition, root*slope, root*(slope/s), connected*(slope*slope)


def calculate(rot,m,degree):
    near = 1/m - sum(1/s for s in rot)
    long = m + sum(1/(m*s)-s-1/s**2 for s in rot)
    parts = [abelian(rot,m,i,degree) for i in range(3)]
    partition = prod(p*p*p for p,_,_,_ in parts)
    simple = sum((x for _,x,_,_ in parts),near)
    diagonal = sum((x for _,_,x,_ in parts),long)
    connected = sum(x for _,_,_,x in parts)
    return (partition*(simple*simple+diagonal+connected)*(m*m)).coeff


def direct(rot,m,degree):
    from kkkl_partial_flux_faces import local, perturb, slope
    base = tuple(map(slope,perturb(rot,m)))
    def terms(i,k):
        for a in range(k+1):
            for b in range(k-a+1):
                for shapes in product(diagrams(a),diagrams(b),diagrams(k-a-b)):
                    weight, factors, _ = local(rot,m,i,shapes)
                    yield weight, tuple(map(slope,factors))
    # Multiply patch jets before multiplying the perturbative jet.
    near,other,long = base
    totals=[(1,near,other,long+near*other)]+[(0,0,0,0)]*degree
    for i in range(3):
        patch=[]
        for k in range(degree+1):
            row=[0]*4
            for wt,(a,b,c) in terms(i,k):
                for j,v in enumerate((1,a,b,a*b+c)):
                    row[j]+=wt*v
            patch.append(row)
        new=[]
        for k in range(degree+1):
            row=[0]*4
            for j in range(k+1):
                a,b,c,d=totals[j]
                e,f,g,h=patch[k-j]
                vals=(a*e,b*e+a*f,c*e+a*g,d*e+b*g+c*f+a*h)
                row=[v+w for v,w in zip(row,vals)]
            new.append(row)
        totals=new
    return tuple(m*m*row[-1] for row in totals)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--order',type=int,default=5)
    args=parser.parse_args()
    for a,b,m in ((2,7,19),(3,5,23),(Q(11,3),Q(7,2),Q(5,3))):
        rot=Q(a),Q(b),1/(Q(a)*b)
        values=calculate(rot,Q(m),args.order)
        assert values==direct(rot,Q(m),args.order)
        print('origin agrees through',args.order,'at',a,b,m,flush=True)
    if args.order >= 2:
        from sympy.polys.fields import field
        from sympy import QQ
        _,a,b,m = field('a,b,m',QQ)
        value = calculate((a,b,1/(a*b)),m,2)[2]
        (shift,scale), = value.denom.to_dict().items()
        coeff = {tuple(i-j for i,j in zip(idx,shift)):v/scale
                 for idx,v in value.numer.to_dict().items()}
        assert len(coeff)==165
        for (i,j,h),v in coeff.items():
            assert coeff.get((j,i,h))==coeff.get((i-j,-j,h))==v
        print('exact fifth-degree origin, two charges:',coeff[0,0,-1],coeff[-1,-1,-2])
