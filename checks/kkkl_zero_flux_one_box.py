"""Signed U(2) and U(3) Haar projections of one KKKL box at a single CP2 patch."""
from fractions import Fraction as Q
from kkkl_rank_one_faces import contributions

def one_box(rots,m,n):
    assert n in (2,3)
    total=0
    for i,s in enumerate(rots):
        t2=rots[(i+2)%3]/s
        A,B,C=m*s**2,s/m,s**3
        self_weight=s*(1-A*t2)*(1-B*t2)/((1-t2)*(1-C*t2))
        # In the local contour expansion |C|>1. Continue rationally afterwards.
        plus=-1
        zero=(A+B+C-1)/C
        minus=(-(1+A+B)*C+A+B+C-1)/C**2
        singlet=zero if n==2 else zero**2-plus*minus
        total-=self_weight*singlet
    return total

if __name__=='__main__':
    for a,b in ((2,7),(3,5)):
        rot=(Q(a),Q(b),Q(1,a*b))
        for m in map(Q,(19,23)):
            assert one_box(rot,m,2)==sum(contributions(rot,m,0,1).values())
    print("Four U(2) one-box checks passed.")
