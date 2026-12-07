"""Independent exact-Q interpolation-rank check for the degree-15 face grid.

The analytic kappa^2 divisibility lemma is an input. This check alone
does not verify any height-integral coefficient.
"""
from fractions import Fraction as F
import json

POINTS = [(1,j,1) for j in range(1,10)] + [(2,j,1) for j in (3,4,5)]

def rank(rows):
    a = [[F(x) for x in row] for row in rows]
    r = 0
    for c in range(len(a[0])):
        p = next((i for i in range(r,len(a)) if a[i][c]), None)
        if p is None:
            continue
        a[r], a[p] = a[p], a[r]
        pivot = a[r][c]
        a[r] = [x/pivot for x in a[r]]
        for i in range(r+1,len(a)):
            m = a[i][c]
            a[i] = [x-m*y for x,y in zip(a[i],a[r])]
        r += 1
    return r

def main():
    certificates = []
    for d in range(10):
        basis = [(d-2*j-3*k,j,k) for k in range(d//3+1)
                 for j in range((d-3*k)//2+1)]
        rows=[]
        for a,b,c in POINTS:
            e1,e2,e3=a+b+c,a*b+b*c+c*a,a*b*c
            rows.append([e1**i*e2**j*e3**k for i,j,k in basis])
        r=rank(rows)
        assert r == len(basis)
        certificates.append({"homogeneous_degree":d,"columns":len(basis),"rank_Q":r})
    print(json.dumps({"status":"PASS","rotation_degree":15,
        "analytic_input":"logarithmic difference divisible by (t1*t2*t3)^2",
        "directions":POINTS,"exact_rank_certificates":certificates,
        "height_coefficients_checked_by_this_script":False},indent=2))

if __name__ == '__main__':
    main()
