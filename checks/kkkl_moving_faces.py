"""Group second-pole residues on the D.1-admitted first vacuum faces at d=5.

Recover Laurent/binomial products before specializing rotations or mass. The
weight 1/3 for the first pole is excluded, as in the preceding finite-face audit.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from math import prod

from kkkl_complete_vacuum_faces import first_faces, residue_at_infinity
from kkkl_cross_flag_walls import fingerprint
from kkkl_partial_flux_faces import normalized_value


def tag(value, primes):
    out=[]
    for prime in primes:
        power=0
        while value.numerator%prime==0:
            value/=prime
            power+=1
        while value.denominator%prime==0:
            value*=prime
            power-=1
        out.append(power)
    assert value==1
    return tuple(out)


def families(rot, mass):
    primes=(int(rot[0]),int(rot[1]),int(mass))
    grouped=defaultdict(Counter)
    for axis,i,p,first,second,long,shapes,scale in first_faces(rot,mass):
        restricted=second.copy()
        for r,e in long.items():
            restricted[r/p]+=e
        first_val=-scale*normalized_value(first,p)
        finite=Q(0)
        for x,e in restricted.items():
            if e>=0:
                continue
            assert e==-1
            # Restrict long factors to z=p, combine zeros and poles, then
            # remove exactly the surviving simple pole at x.
            rest=restricted.copy()
            del rest[x]
            sig,value=fingerprint(rot,mass,shapes,first,rest,{},p,p*x)
            assert value==-first_val*normalized_value(rest,x)
            finite+=value
            grouped[axis,i,tag(x,primes)][sig]+=1
        assert finite+first_val*(1+residue_at_infinity(restricted))==0
    return grouped


def valuation(signature):
    _,mono,bins=signature
    lo=mono[2]+sum(min(0,p[2])*n for p,n in bins)
    hi=mono[2]+sum(max(0,p[2])*n for p,n in bins)
    return lo,hi


if __name__=='__main__':
    rot=(Q(2),Q(7),Q(1,14))
    groups=families(rot,Q(19))
    assert len(groups)==108
    short={key[1:]:value for key,value in groups.items() if key[0]==0}
    print('per axis',len(short),'locations, signature sums',len(set(tuple(sorted(c.items())) for c in short.values())))
    print('distinct mass-dependent sums',len(set(tuple(sorted(c.items())) for k,c in short.items() if k[1][2])))
    classes=Counter((bool(point[2]),tuple(sorted(terms.items())))
                    for (patch,point),terms in short.items())
    assert Counter((moving,n) for (moving,_),n in classes.items())=={
        (False,3):6, (True,3):12}
    print('per first axis: six fixed and twelve moving signature sums, each repeated three times')
