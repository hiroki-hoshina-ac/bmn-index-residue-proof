"""KLP (6.11) and Okazaki (2.9), (A.11): independent fugacity checks."""
from fractions import Fraction
from itertools import combinations
from math import prod

import sympy as sp


def occupation(z):
    return z/(1-z)


def height_letter(weights):
    """The height theorem has coefficient D times the rank tower u/(1-u)."""
    return (prod(1-a*b for a,b in combinations(weights,2))
            / (prod(1-z for z in weights)*(1-prod(weights))))


def klp_letter(weights):
    return 1+sum(map(occupation,weights))-occupation(prod(weights))


def m2_flux_sum(x):
    a,b,c,d = x
    weights = a,b,c*d
    q = prod(x)
    zero = (sum(map(occupation,weights))-occupation(q)
            + a*b*(1-c*d)/((1-q)*(1-a)*(1-b)))
    return zero+(occupation(c)+occupation(d))*height_letter(weights)


def graviton_letter(x):
    q = prod(x)
    return (prod(1-q/z for z in x)/prod(1-z for z in x)
            -(1-q+q*q))/(1-q)**2


def check():
    x = sp.symbols('x1:5')
    assert sp.cancel(height_letter(x[:3])-klp_letter(x[:3])) == 0
    assert sp.cancel(m2_flux_sum(x)-graviton_letter(x)) == 0
    for i in range(30):
        weights = tuple(Fraction(1,n) for n in (2+i, 5+2*i, 11+3*i, 17+4*i))
        if i < 20:
            assert height_letter(weights[:3]) == klp_letter(weights[:3])
        assert m2_flux_sum(weights) == graviton_letter(weights)
    print('KLP (6.11): polynomial identity and 20 rational triples')
    print('Okazaki (A.11) versus (2.9): polynomial identity and 30 rational quadruples')


if __name__ == '__main__':
    check()
