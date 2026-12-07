"""Mass denominators on D.1-admitted first faces of the partial flux at d=5.

Every finite second pole is simple after restricting the long root to z=p.
A monomial prefactor contains all additional mass dependence of the measure.
"""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod
from kkkl_cross_flag_walls import patch_rows,fingerprint
from kkkl_partial_flux_faces import perturb,normalized_value
from kkkl_moving_faces import tag
def audit(a,b,mm,return_products=False):
    mass=Q(mm)
    rot=(Q(a),Q(b),Q(1,a*b))
    tabs=[[list(patch_rows(rot,mass,i,d,(1,0,-1))) for d in range(3)] for i in range(3)]
    near,_,long=perturb(rot,mass)
    flags=Counter()
    centers=defaultdict(Counter)
    columns=defaultdict(Counter)
    den=set()
    mass_degrees=set()
    for d in range(3):
        for e in range(3-d):
            for rows in product(tabs[0][d],tabs[1][e],tabs[2][2-d-e]):
                fs=[near.copy(),near.copy(),long.copy()]
                for _,f,w,_ in rows:
                    for g,h in zip(fs,f):g.update(h)
                for patch,(_,f,w,_) in enumerate(rows):
                    assert not w[2]
                    for axis in (0,1):
                        for p,angle in w[axis].items():
                            exp=fs[axis][p]
                            flags['first',exp,angle]+=1
                            if exp>=0:continue
                            # Include the first angular weight. Split coincident
                            # patch owners additively as in D.1.
                            assert exp==-1
                            first=fs[axis].copy()
                            del first[p]
                            scale=-angle*mass**2/p*prod(t[0] for t in rows)*normalized_value(first,p)
                            rest=fs[1-axis].copy()
                            for r,n in fs[2].items():rest[r/p]+=n
                            for x,n in rest.items():
                                if n>=0:continue
                                flags['second',n]+=1
                                assert n==-1
                                reg=rest.copy();del reg[x]
                                shapes=tuple(t[3] for t in rows)
                                sig,value=fingerprint(rot,mass,shapes,first,reg,{},p,p*x)
                                expected=-scale/x*normalized_value(reg,x)
                                assert angle*mass**2/(p*x)*value==expected
                                centers[axis,patch,p][x]+=expected
                                sign,mono,bins=sig
                                offset=tag(mass**2/(p*x),(a,b,mm))
                                key=(1,tuple(u+v for u,v in zip(mono,offset)),bins)
                                columns[axis,patch,p,x][key]+=sign*angle
                                den.update(k for (u,v,k),n in sig[2] if n<0)
                                mass_degrees.add(tag(x,(a,b,mm))[2])
    assert flags=={('first',-1,Q(1,3)):54,('first',-1,Q(1,2)):12,('second',-1):186}
    assert mass_degrees=={0,1} and den<={-1,0,1}
    assert len(centers)==18 and all(all(c.values()) for c in centers.values())
    print('admitted first poles: 54 vertices and 12 edges; 186 second residues')
    print('second mass powers',sorted(mass_degrees),'denominator mass powers',sorted(den))
    print('geometric flags',sum(map(len,centers.values())))
    if return_products:
        return list(columns.values())
    return {k:sum((len(col) for (axis,i,p),col in centers.items() if axis==k),0) for k in (0,1)}

if __name__=='__main__':
    assert audit(2,7,19)==audit(3,5,23)=={0:39,1:39}
