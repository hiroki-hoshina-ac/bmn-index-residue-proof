"""Exact Laurent certificate of the vacuum finite faces plus the degree-four mixed fluxes."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from kkkl_cross_flag_walls import fingerprint,patch_rows
from kkkl_mixed_wall_columns import build
from kkkl_mixed_period_relations import evaluate
from kkkl_moving_faces import tag
from kkkl_partial_flux_faces import perturb
from kkkl_laurent_cert import candidate,certify


def cluster_rows(rot,m,degree,flux):
    tables=[[list(patch_rows(rot,m,i,d,flux)) for d in range(degree+1)] for i in range(3)]
    for i in range(degree+1):
        for j in range(degree+1-i):
            yield from product(tables[0][i],tables[1][j],tables[2][degree-i-j])


def mixed_terms(degree):
    """Origin and positive equal-flux poles for the two mixed sectors."""
    rot=(Q(2),Q(7),Q(1,14))
    m=Q(19)
    total=Counter()
    for col in build(degree=degree).values():
        total.update(col)
    for rows in cluster_rows(rot,m,degree,(0,0,0)):
        shapes=tuple(row[3] for row in rows)
        (sg,mono,bins),_=fingerprint(rot,m,shapes,{},{},{},1,1)
        roots=Counter({Q(1):2})
        for row in rows:
            roots.update(row[1][0])
        # Both equal-flux sectors: m dz/z^2 times the normalized product.
        for r,n in roots.items():
            if n:
                shift=tag(m/r,(2,7,19))
                key=(1,tuple(a+b for a,b in zip(mono,shift)),bins)
                total[key]-=sg*n
    return total


def collect():
    rot=(Q(2),Q(7),Q(1,14))
    m=Q(19)
    total=mixed_terms(3)
    count=0
    for rows in cluster_rows(rot,m,4,(2,0,-2)):
        for axis in (0,1):
            active=[(i,p,wt) for i,row in enumerate(rows) for p,wt in row[2][axis].items() if wt]
            if not active:continue
            (i,p,wt),=active
            assert p==rot[i]**-4 and wt==Q(1,3)
            roots=perturb(rot,m)[2].copy()
            for row in rows:roots.update(row[1][axis])
            assert roots.pop(p)==-1
            (sg,mono,bins),_=fingerprint(rot,m,tuple(row[3] for row in rows),roots,{},{},p,p)
            total[1,mono,bins]-=sg*wt
            count+=1
    assert count==6
    return {k:v for k,v in total.items() if v}


def polynomial(terms):
    here=Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        out=Path(tmp)
        exe=out/'laurent'
        run(['g++','-O3',here/'kkkl_laurent_cert.cc','-lgmpxx','-lgmp','-o',exe],check=True)
        got=candidate(terms,exe)
        certify(terms,got,exe,out/'cert.dat')
    return got


if __name__=='__main__':
    from kkkl_u3_trial import sectors
    terms=collect()
    for a,b,m in [(2,7,19),(3,5,23)]:
        params=tuple(map(Q,(a,b,m)))
        data=sectors((Q(a),Q(b),Q(1,a*b)),Q(m),4)
        assert evaluate(terms,params)==data['mixed_pair']+data['vacuum_faces']
    got=polynomial(terms)
    print('fourth degree combined mixed sectors and finite vacuum faces:',
          len(got),'Laurent terms; zero rotation weight at mass one:',got.get((0,0,1),0))
    # Treat the one-box partial flux directly as a rational function of all
    # three fugacities. The graph stores arm/leg operations at generic primal
    # values so that equal monomials and the order of each pole are resolved.
    from kkkl_trace_face_trial import Expr,node
    from kkkl_partial_flux_faces import compute
    from sympy.polys.fields import field
    from sympy import QQ
    _,a,b,m=field('a,b,m',QQ)
    aa,bb,mm=[Expr(v,node('v',j,0)) for j,v in enumerate((2,7,19))]
    part=compute((aa,bb,1/(aa*bb)),mm,1)
    exprs=[part[k] for k in ('origin','face0','face1')]
    from kkkl_degree_four_projection import replay_graph
    full=Counter(got)
    full[0,0,4]-=1
    partial=[]
    for v in replay_graph(exprs,(a,b,m)):
        (shift,scale),=v.denom.to_dict().items()
        target=(shift[0],shift[1],shift[2]+1)
        for exps,c in v.numer.to_dict().items():
            powers=tuple(e-s for e,s in zip(exps,shift))
            coeff=c/scale
            full[powers]+=Q(int(coeff.numerator),int(coeff.denominator))
        coefficient=v.numer.to_dict().get(target,0)/scale
        partial.append(Q(int(coefficient.numerator),int(coefficient.denominator)))
    from kkk_lens_origin_d5 import origin
    vacuum=origin()
    # x^d prod_i(p_i/x)^u_i, u=(1,1,1) gives the reflected charge at d=4.
    assert vacuum[4,1,1,1]==vacuum[5,2,2,2]==-24
    assert vacuum[3,0,0,1]==vacuum[5,2,2,3]==9
    print('fourth degree partial origin / faces:',partial,'and vacuum origin:',vacuum[4,1,1,1])
    assert partial==[-13,4,4]
    projected=got[0,0,1]+sum(partial)
    assert projected==21 and projected+vacuum[4,1,1,1]==-3

    for (d,i,j,k),w in vacuum.items():
        if d==4:
            full[i-k,j-k,4-i-j-k]+=w
    full={powers:w for powers,w in full.items() if w}
    from kkkl_degree_four_physical_span import physical_orbits
    allowed={(i-k,j-k,h) for h,orbit in physical_orbits() for i,j,k in orbit}
    assert set(full)<=allowed
    for h,orbit in physical_orbits():
        assert len({full.get((i-k,j-k,h),0) for i,j,k in orbit})==1
    print('physical support and S3 invariance verified for',len(full),'terms')
    print('fourth degree m^-1:',{(i,j):w for (i,j,h),w in full.items() if h==-1})
    print('fourth degree m^-2:',{(i,j):w for (i,j,h),w in full.items() if h==-2})
    # KKKL (3.78): the sum of all U(3) third-degree sectors at m^1.
    reflected = {(2,0):1,(0,2):1,(-2,-2):1,(-1,0):-1,(0,-1):-1,(1,1):-1}
    assert {(i,j):w for (i,j,h),w in full.items() if h==-1}==reflected
