"""Mixed flux: all positive one-variable U(2) face periods, including the spectator."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import prod
from kkkl_cross_flag_walls import fingerprint,patch_rows
from kkkl_first_face_factorization import Binomials
from kkkl_moving_faces import tag
from kkkl_three_period_span import binom


def build(degree=4):
    a,b,m=2,7,19
    primes=(a,b,m)
    rot=(Q(a),Q(b),Q(1,a*b))
    mass=Q(m)
    # Fix one of each reciprocal pair. Pole enumeration after the U(2) patch sum.
    poles=sorted({(rot[(i+1)%3]/s)**u*(rot[(i+2)%3]/s)**v
                  for i,s in enumerate(rot) for u in range(1,degree+1) for v in range(1,degree//u+1)})
    assert len(poles)==3*sum(degree//u for u in range(1,degree+1))
    assert not set(poles)&{1/p for p in poles}
    cols={p:Counter() for p in poles}
    tabs=[[list(patch_rows(rot,mass,i,d,(0,0,0))) for d in range(degree+1)] for i in range(3)]
    max_order=0
    for d in range(degree+1):
        for e in range(degree+1-d):
            for rows in product(tabs[0][d],tabs[1][e],tabs[2][degree-d-e]):
                roots=Counter({Q(1):2})
                for _,fs,_,_ in rows:roots.update(fs[0])
                active=[p for p in poles if roots[p]<0]
                if not active:continue
                self_sig,_=fingerprint(rot,mass,tuple(row[3] for row in rows),{},{},{},1,1)
                for p in active:
                    order=-roots[p]
                    max_order=max(max_order,order)
                    base=Binomials(primes,self_sig)
                    base.sign*=(-1)**order
                    for j,v in enumerate(tag(mass/p,primes)):base.mono[j]+=v
                    for r,n in roots.items():
                        if r!=p and n:base.binomial(p/r,n)
                    # z=p(1+h). Haar density incl. both equal-flux sectors:
                    # m*(1-z)^2 dz/z^2, with (1-z)^2 in roots. Normalized
                    # factors (1-z/r)^n give -X/(1-X) for a first derivative.
                    jet=[Counter() for _ in range(order)]
                    key=base.signature()
                    jet[0][key]=1
                    for r,n in roots.items():
                        if r==p or not n:continue
                        x=p/r
                        new=[v.copy() for v in jet]
                        for j,terms in enumerate(jet):
                            for sig,coef in terms.items():
                                for ell in range(1,order-j):
                                    w=(-1)**ell*binom(n,ell)
                                    if not w:continue
                                    term=Binomials(primes,sig)
                                    for i,v in enumerate(tag(x,primes)):term.mono[i]+=ell*v
                                    term.binomial(x,-ell)
                                    new[j+ell][term.signature()]+=coef*w
                        jet=new
                    for j,terms in enumerate(jet):
                        for (sg,mono,fs),coef in terms.items():
                            cols[p][1,mono,fs]+=sg*coef*binom(-2,order-1-j)
    print('mixed residue order before patch sum',max_order,'periods',len(cols),flush=True)
    return {tag(p,(a,b)):{k:w for k,w in c.items() if w} for p,c in cols.items()}


from kkkl_mixed_flux_four_boxes import local,at,mul,inv,integrate,sector
from fractions import Fraction as Q
from collections import Counter
from itertools import product
from math import prod
def grouped_patch_residues(rots,m,k=4):
    tabs=[];abelian=[1]+[0]*k
    for i,s in enumerate(rots):
        r1,r2=[rots[(i+j)%3]/s for j in (1,2)]
        ab=[];tab=[]
        for n in range(k+1):
            f,roots=local(n,s,r1,r2,m,1)
            assert not roots;ab.append(f[0]);tab.append(local(n,s,r1,r2,m,2))
        abelian=mul(abelian,ab)[:k+1];tabs.append(tab)
    result=Counter()
    for ns in product(range(k+1),repeat=3):
        d=k-sum(ns)
        if d<0:continue
        f,roots=[1],[]
        for i,n in enumerate(ns):
            g,r=tabs[i][n]
            f=mul(f,g);roots+=r
        assert len(set(roots))==len(roots)
        result[0]+=2*m*abelian[d]*integrate(f,roots,set())
        for p in roots:
            res=at(f,p)*(p-1)**2/(p*p*prod(p-r for r in roots if r!=p))
            result[p]+=m*abelian[d]*res
    assert all(result[p]==-result[1/p] for p in result if p)
    return result


def check(cols):
    from kkkl_mixed_period_relations import evaluate
    for a,b,m in ((2,7,19),(3,5,23)):
        params=tuple(map(Q,(a,b,m)))
        rot=(*params[:2],1/(params[0]*params[1]))
        expected=grouped_patch_residues(rot,params[2])
        for exps,col in cols.items():
            p=prod(t**j for t,j in zip(rot,exps))
            value=evaluate(col,params)
            assert value==expected[p]==-expected[1/p]
        print('matched 48 residues:',a,b,m,flush=True)

if __name__=='__main__':
    check(build())
