"""Principal parts in the mass of 21 vacuum flag functions at degree five.

The instanton numerator after removing the mass-dependent perturbative factor
is Laurent of degree -15..15. Interpolation of m^15 times its coefficients is
therefore exact. The 32nd value checks reconstruction. No index data enter.
"""
from fractions import Fraction as Q
from collections import Counter
from math import factorial, prod
from itertools import permutations
import sympy as S
from kkkl_triple_flag_jets import periods
from kkkl_cross_flag_walls import flags, patch_rows
from kkkl_triple_flag_jets import family
from kkkl_partial_flux_faces import perturb
from kkkl_flag_inventory import long_measure

X=S.Symbol('m')
one=S.Poly(1,X,domain=S.QQ)
def linear(q):return S.Poly(X-q,X,domain=S.QQ)
def den_poly(ds):return prod((linear(r)**n for r,n in ds.items()),start=one)
def interpolator(nodes):
    total=den_poly(Counter(nodes))
    return [total.exquo(linear(x)).mul_ground(1/Q(total.diff().eval(x))) for x in nodes]
def interp(vals,basis):return sum((b.mul_ground(v) for b,v in zip(basis,vals)),one*0)
def poles(N,D):
    # At every nonzero root report the full principal part. All other factors
    # are invertible there. Use exact Taylor coefficients in m-r.
    den=den_poly(D)
    rows={}
    for r,k in D.items():
        if not r or k<=0:continue
        reg=den.exquo(linear(r)**k)
        c=[]; nn=N; dd=reg
        for j in range(k):
            c.append((nn.eval(r)/factorial(j),dd.eval(r)/factorial(j)))
            nn,dd=nn.diff(),dd.diff()
        vals=[]
        for j,(n,_) in enumerate(c):
            v=(n-sum(c[i][1]*vals[j-i] for i in range(1,j+1)))/c[0][1]
            vals.append(v)
            if v:rows[r,k-j]=v
    return rows
def complete(rot,p,q,L,A,mode):
    """Restore G times the stripped residue plus its log-derivative correction.

    The leading stripped integrand is A/(u*v*(u+v)). Its first-order
    product with G contributes d_u log(G) for w-first, and
    (d_v-d_u) log(G) for long-first. L and A already include m^15.
    """
    D=Counter(); log=Counter(); const=0; pref=Q(1); km=0
    for axis,(zz,func) in enumerate(((p,lambda m:perturb(rot,m)[2]),(q,lambda m:perturb(rot,m)[2]),(p*q,lambda m:long_measure(rot,m)))):
        for rr,e in func(Q(19)).items():
            if e>=0:continue
            sig=1 if rr.numerator%19==0 else -1
            assert (rr.numerator%19==0) != (rr.denominator%19==0)
            alpha=rr/(Q(19)**sig)
            root=(zz/alpha)**sig
            n=-e
            D[root]+=n
            if sig==1:km+=n
            else:pref*=(-root)**n
            sign=((-1,1,0) if mode==2 else (1,0,1))[axis]
            log[root]+=n*sign*sig*root
            if sig==-1:const-=n*sign
    ls=Counter({r:1 for r,c in log.items() if c})
    ld=den_poly(ls)
    ln=ld.mul_ground(const)
    for r in ls:ln+=ld.exquo(linear(r)).mul_ground(log[r])
    N=(L*ld+A*ln).mul_ground(pref)
    D.update(ls)
    if km>=15:N*=linear(0)**(km-15)
    else:D[0]+=15-km
    return N,D

def older(rot,sig):
    """Convert a signed Laurent binomial signature to a rational mass function."""
    sign,mono,factors=sig
    pref=Q(sign)*rot[0]**mono[0]*rot[1]**mono[1]
    powers=Counter({Q(0):mono[2]})
    for (u,v,k),n in factors:
        c=rot[0]**u*rot[1]**v
        if not k:pref*=(1-c)**n
        elif k==1:
            pref*=(-c)**n;powers[1/c]+=n
        else:
            assert k==-1
            powers[c]+=n;powers[0]-=n
    return den_poly(+powers).mul_ground(pref),-powers

def origin_witness(rot, mass):
    """The perturbative and off-diagonal holonomy factors are one at z=w=0."""
    coeff = [[sum(row[0] for row in patch_rows(rot, mass, i, d, (2, 0, -2)))
              for d in range(6)] for i in range(3)]
    value = sum(coeff[0][a]*coeff[1][b]*coeff[2][5-a-b]
                for a in range(6) for b in range(6-a))
    modulus = 1000003
    tag = value.numerator * pow(value.denominator, -1, modulus) % modulus
    assert tag
    print('nonzero vacuum origin at mass', mass, 'mod', modulus, '=', tag)
    return tag


def rank_audit(data,rot):
    witness_mass = 23 if rot[:2] == (Q(3), Q(5)) else 19
    origin_witness(rot, Q(witness_mass))
    rational=[]
    labs=family(rot,5)
    nodes=list(data)[:31]
    basis=interpolator(nodes)
    withheld=list(data)[31]
    matrices=[]
    checked=periods(int(rot[0]),int(rot[1]),19,5)
    for mode,family_name in ((2,'mixed'),(1,'mixed'),(1,'diag')):
        for (p,q),lab in labs.items():
            if lab[0]!=family_name or (lab[0]=='mixed' and lab[-1]):continue
            pol=[]
            for key in (mode,3):
                P=interp([m**15*data[m][lab][key] for m in nodes],basis)
                assert P.eval(withheld)==withheld**15*data[withheld][lab][key]
                pol.append(P)
            N,D=complete(rot,p,q,*pol,mode)
            assert N.eval(19)/den_poly(D).eval(19)==checked[lab][mode]
            rational.append((N,D))
            matrices.append(poles(N,D))
    older_data=flags(rot,Q(19))
    for i,j in permutations(range(3),2):
        sig=older_data[i,j][0][4]
        N,D=older(rot,sig)
        assert N.eval(19)/den_poly(D).eval(19)==older_data[i,j][0][2]
        rational.append((N,D))
        matrices.append(poles(N,D))
    keys=sorted(set().union(*(c.keys() for c in matrices)))
    M=S.Matrix([[col.get(key,0) for col in matrices] for key in keys])
    rank=M.rank()
    assert rank==18 and M.shape==(195,21)
    assert M[:,list(range(6))+list(range(15,21))].rank()==12
    nulls=M.nullspace()
    for i,v in enumerate(nulls):
        nonzero={j:x for j,x in enumerate(v) if x}
        j=2*i
        assert nonzero=={j:-1,j+1:1,j+6:-1,j+7:1}
        # Cross-multiply the full rational functions. A zero principal part
        # alone would also allow a nonzero Laurent polynomial.
        common=Counter()
        for j in nonzero:
            common |= rational[j][1]
        num=one*0
        for j,w in nonzero.items():
            N,D=rational[j]
            num+=(N*den_poly(common-D)).mul_ground(w)
        print('null',i,'full mass numerator zero',num.is_zero,flush=True)
        assert num.is_zero
    print('matrix',M.shape,'mixed differences + old rank 12; full rank',rank,flush=True)
    cols=M.rref()[1]
    rows=M[:,cols].T.rref()[1]
    assert M.extract(rows,cols).det(method='domain-ge')!=0
    print('pivot cols (0-based)',cols,'witness rows (mass, pole order)',
          [(str(keys[i][0]),keys[i][1]) for i in rows],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--rot',type=int,nargs=2,default=(2,7))
    args=parser.parse_args()
    a,b=args.rot
    # Nodes must be coprime to both rotations. The hard-coded signature
    # uses 19 as the separate check mass and assumes distinct prime inputs.
    nodes=(29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,
           107,109,113,127,131,137,139,149,151,157,163,167,173,179)
    assert a!=b and all(S.isprime(x) for x in (a,b)) and not ({a,b}&{19,*nodes})
    data={m:periods(a,b,m,5,strip=True) for m in nodes}
    rank_audit(data,(Q(a),Q(b),Q(1,a*b)))
