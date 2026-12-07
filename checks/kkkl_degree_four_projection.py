"""Unitary, rotation-symmetric degree-four projection with two face normalizations."""
from fractions import Fraction as Q
from itertools import combinations_with_replacement, permutations
from math import prod
import sympy as sp

from kkkl_u3_trial import sectors
from kkkl_mixed_flux_four_boxes import sector as positive_pole_mixed


def rotations(a,b):
    return (Q(a),Q(b),Q(1,a*b))


def columns(r,m):
    data=sectors(r,m,4)
    vacuum=data.pop('vacuum_faces',0)
    partial=data.pop('partial_face0',0)+data.pop('partial_face1',0)
    return sum(data.values()),vacuum,partial


def project_mass(exponents,h,nodes):
    """Linear functional exact on every monomial of the prescribed interval."""
    mat=sp.Matrix([[sp.Rational(x)**k for x in nodes] for k in exponents])
    rhs=sp.Matrix([int(p==h) for p in exponents])
    weights=[Q(v) for v in mat.inv()*rhs]
    assert all(sum(w*x**k for w,x in zip(weights,nodes))==int(k==h)
               for k in exponents)
    return weights


def replay_graph(results,variables):
    from kkkl_trace_face_trial import nodes
    from sympy import QQ
    live={v.i for v in results}
    for idx in range(len(nodes)-1,-1,-1):
        op,i,j=nodes[idx]
        if idx in live and op not in ('v','c'):live.update((i,j))
    values={}
    for idx in sorted(live):
        op,i,j=nodes[idx]
        if op=='c':v=QQ(i,j)
        elif op=='v':v=variables[i]
        elif op=='+':v=values[i]+values[j]
        elif op=='-':v=values[i]-values[j]
        elif op=='*':v=values[i]*values[j]
        else:v=values[i]/values[j]
        values[idx]=v
    return [values[v.i] for v in results]


def calibration():
    # At these generic rotations determine the full rational functions of m,
    # including out-of-band powers, from the operations of the residue code.
    from kkkl_trace_face_trial import Expr,node
    from sympy import QQ
    from sympy.polys.fields import field
    a,b,m=[Expr(v,node('v',j,0)) for j,v in enumerate((2,7,19))]
    results=columns((a,b,1/(a*b)),m)
    _,symbol=field('m',QQ)
    jets=[]
    for aa,bb in ((2,7),(3,5)):
        # Trace the expression graph only once. Generic rotations are checked
        # against the direct evaluation at an unused mass below.
        cols=[]
        for value,expected in zip(replay_graph(results,(QQ(aa),QQ(bb),symbol)),
                                  columns(rotations(aa,bb),Q(31))):
            ((offset,),scale),=value.denom.to_dict().items()
            co={h-offset:Q(c.numerator,c.denominator)/Q(scale.numerator,scale.denominator) for (h,),c in value.numer.to_dict().items()}
            assert sum(c*Q(31)**k for k,c in co.items())==expected
            cols.append(co)
        jets.append(cols)
    # h=7 is forbidden everywhere, h=4 has J=R2=0 and is a rotation scalar.
    rows=[[co.get(7,0) for co in jets[0]],
          [x.get(4,0)-y.get(4,0) for x,y in zip(*jets)]]
    mat=sp.Matrix(rows)
    assert mat[:,1:].rank()==2
    weights=mat[:,1:].inv()*(-mat[:,0])
    assert list(weights)==[1,1]
    print('multipliers relative to the two unit face sums:',list(weights),flush=True)
    return weights


def project(angles):
    # h=1 leaves u1+u2+u3=3 and ui+uj>=0, whence -3<=ui<=3.
    orbits=[tuple(sorted(set(permutations(u))))
            for u in combinations_with_replacement(range(-3,4),3)
            if sum(u)==3 and u[0]+u[1]>=0]
    assert len(orbits)==7
    rots=[rotations(a,b) for a,b in angles]
    mat=sp.Matrix([[sum(prod(s**i for s,i in zip(r,u)) for u in orbit)
                    for r in rots] for orbit in orbits])
    rhs=sp.Matrix([int(orbit==((1,1,1),)) for orbit in orbits])
    angular=[Q(v) for v in mat.inv()*rhs]
    nodes=list(map(Q,(17,19,23,29,31,37,41)))
    weights=project_mass(range(-2,5),1,nodes)
    result=0
    for r,v in zip(rots,angular):
        for m,w in zip(nodes,weights):
            result+=v*w*sum(columns(r,m))
    return result


if __name__=='__main__':
    calibration()
    for a,b in ((2,7),(3,5),(5,11)):
        r=rotations(a,b)
        assert positive_pole_mixed(r,Q(19),3)==sectors(r,Q(19),4)['mixed_pair']
    for pts in (((2,7),(3,5),(5,11),(2,11),(3,7),(5,7),(7,11)),
                ((2,13),(3,11),(7,13),(5,13),(2,17),(3,17),(5,17))):
        ans=project(pts)
        assert ans==-3
        print('fourth degree, m^1, zero rotation weight:',ans,flush=True)
