"""Origin residue in the vacuum-flux sector, KKKL (3.66)-(3.67), (4.6).
Uses vacuum-normalized U(1)^3 instantons at the origin, not other poles.
"""
from collections import Counter
from afimy_cp2_d5 import MAX, ONE, X, Y, P, add, multiply, pe, u3

def origin():
    # Single free tensor, with xy=p1 p2 Q. Three independent abelian colors.
    letter = Counter((X,Y,add(*P)))
    for i in range(3):
        letter[add(P[i-1],P[i-2])] -= 1
    for p in P:
        letter = multiply(letter,{tuple(k*z for z in p):1 for k in range(MAX+1)})
    return pe({key:3*c for key,c in letter.items()})

if __name__ == "__main__":
    z, full = origin(), u3()
    # Pure x^3 in KKKL (3.78), vacuum-flux line.
    assert z[(3,0,0,0)] == 10
    for key in ((5,2,2,2),(5,2,2,3)):
        print(key, z[key], full[key], full[key]-z[key])
