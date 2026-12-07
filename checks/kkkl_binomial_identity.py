"""Encode a cleared Laurent numerator into a single signed integer.

Mixed-radix strides distinguish all monomials in the exponent box. A power of
two above the coefficient bound makes a vanishing integer an exact certificate.
"""
from fractions import Fraction as Q

def reduced(d):
    assert all(Q(2*w).denominator==1 for w in d.values())
    rows=[(tuple(mono),dict(fs),int(2*w)) for (_,mono,fs),w in d.items() if w]
    keys=set.union(*(set(f) for _,f,_ in rows))
    minimum={k:min(f.get(k,0) for _,f,_ in rows) for k in keys}
    return [(m,{k:f.get(k,0)-v for k,v in minimum.items() if f.get(k,0)>v},c) for m,f,c in rows]

def boxes(rows):
    lo=[min(m[i]+sum(min(k[i],0)*n for k,n in f.items()) for m,f,c in rows) for i in range(3)]
    hi=[max(m[i]+sum(max(k[i],0)*n for k,n in f.items()) for m,f,c in rows) for i in range(3)]
    return lo,hi

def emit(d, stream):
    rows=reduced(d)
    lo,hi=boxes(rows)
    stride=(1,hi[0]-lo[0]+1,(hi[0]-lo[0]+1)*(hi[1]-lo[1]+1))
    # L1 norm after expanding every binomial bounds each signed coefficient.
    bits=sum(abs(c)*(1<<sum(f.values())) for _,f,c in rows).bit_length()+1
    dot=lambda a:sum(x*y for x,y in zip(a,stride))
    print(len(rows),file=stream)
    for m,f,c in rows:
        exp=dot(tuple(x-y for x,y in zip(m,lo)))
        powers=[]
        for k,n in f.items():
            step=dot(k)
            if step<0:
                exp+=step*n
                step=-step
                if n%2:c=-c
            powers.extend([step*bits]*n)
        assert exp>=0
        print(c,exp*bits,len(powers),*sorted(powers),file=stream)
