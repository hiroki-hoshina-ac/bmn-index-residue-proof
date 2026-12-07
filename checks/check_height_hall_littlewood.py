"""Check the face partition function and its first normal derivative by binomial CT."""
from fractions import Fraction
from math import comb

from check_height_binomial_series import direct
from check_height_haar_series import partitions


def verify(a, b, degree, height):
    # At t=(a*x,b*x,j*x), the coefficient of x^d is polynomial in j
    # of degree <=d. The exact forward differentiation weights at zero
    # isolate the first normal derivative without a finite-difference limit.
    weights = {j: Fraction((-1)**(j+1)*comb(degree,j),j)
               for j in range(1,degree+1)}
    weights[0] = -sum(weights.values())
    for k in range(degree+1):
        assert sum(w*j**k for j,w in weights.items()) == int(k==1)

    def convolution(p, q):
        return [sum(p[i]*q[d-i] for i in range(d+1)) for d in range(degree+1)]

    # log of the face product: the three alphabets 1, q^i, t^i (i>=1).
    face = [[1]+[0]*degree]
    for n in range(1,height+1):
        row = [0]*(degree+1)
        for k in range(1,n+1):
            for r in range(1,k+1):
                if k%r:
                    continue
                letter = [0]*(degree+1)
                letter[0] = 1
                for d in range(r,degree+1,r):
                    letter[d] = a**d+b**d
                term = convolution(letter,face[n-k])
                for d in range(degree+1):
                    row[d] += Fraction(k,n*r)*term[d]
        face.append(row)

    for n in range(1,height+1):
        base = [0]*(degree+1)
        linear = base.copy()
        for j,w in weights.items():
            for shape in partitions(n):
                values = direct(shape,(a,b,j),degree)
                for d,v in values.items():
                    linear[d] += w*v
                    if j==0:
                        base[d] += v
        assert base==face[n]
        # In these coordinates [j] log J = x*(1-a*b*x^2)*u/(1-u).
        predicted = [0]*(degree+1)
        for lower in face[:n]:
            for d in range(1,degree+1):
                predicted[d] += lower[d-1]
                if d>=3:
                    predicted[d] -= a*b*lower[d-3]
        assert predicted==linear
        print((a,b),n,degree,base[-1],linear[-1],flush=True)


if __name__=='__main__':
    verify(2,3,7,4)
    verify(3,5,6,4)

