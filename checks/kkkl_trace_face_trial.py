"""Record exact arithmetic after resolving the contour combinatorics at a generic point."""
from fractions import Fraction
from sys import argv
from kkkl_u3_trial import sectors

nodes=[]
ids={}

def node(op,a,b):
    key=(op,a,b)
    if key not in ids:
        ids[key]=len(nodes)
        nodes.append(key)
    return ids[key]

class Expr:
    def __init__(self,v,i=None):
        self.v=Fraction(v)
        self.i=node('c',self.v.numerator,self.v.denominator) if i is None else i

    def op(self,other,op):
        o=other if isinstance(other,Expr) else Expr(other)
        a,b=self.i,o.i
        if op in ('+','*') and a>b:a,b=b,a
        i=node(op,a,b)
        if op=='+':v=self.v+o.v
        elif op=='-':v=self.v-o.v
        elif op=='*':v=self.v*o.v
        else:v=self.v/o.v
        return Expr(v,i)

    def __hash__(self):return hash(self.v)
    def __bool__(self):return bool(self.v)
    def __eq__(self,o):return self.v==(o.v if isinstance(o,Expr) else o)
    def __add__(self,o):return self.op(o,'+')
    __radd__=__add__
    def __mul__(self,o):return self.op(o,'*')
    __rmul__=__mul__
    def __sub__(self,o):return self.op(o,'-')
    def __rsub__(self,o):return Expr(o).op(self,'-')
    def __truediv__(self,o):return self.op(o,'/')
    def __rtruediv__(self,o):return Expr(o).op(self,'/')
    def __neg__(self):return self*(-1)
    def __pow__(self,k):
        if k==0:return Expr(1)
        if k<0:return 1/self**(-k)
        if k==1:return self
        sq=self**(k//2)
        out=sq*sq
        return out*self if k%2 else out

def write_expression(total,stream):
    # Discard intermediate nodes not used by the final arithmetic.
    live={total.i}
    for i in range(len(nodes)-1,-1,-1):
        if i in live and nodes[i][0] not in ('c','v'):live.update(nodes[i][1:])
    ordered=sorted(live)
    new={n:i for i,n in enumerate(ordered)}
    for j in ordered:
        op,a,b=nodes[j]
        if op not in ('c','v'):a,b=new[a],new[b]
        print(op,a,b,file=stream)
    return len(ordered)


def main():
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument('--seed',nargs=3,type=Fraction,default=(2,7,19))
    parser.add_argument('--part',default='full')
    args=parser.parse_args()
    base=args.seed
    a,b,m=[Expr(v,node('v',j,0)) for j,v in enumerate(base)]
    out=sectors((a,b,1/(a*b)),m,5)
    if args.part=='full':
        total=sum(out.values())
    elif args.part=='remainder':
        total=sum(value for name,value in out.items() if name!='vacuum_origin')
    elif args.part=='vacuum_faces_and_mixed':
        total=out['vacuum_faces']+out['mixed_pair']
    elif args.part in out:
        total=out[args.part]
    else:
        raise ValueError(f'unknown part {args.part}, available {tuple(out)}')
    import sys
    count=write_expression(total,sys.stdout)
    from sys import stderr
    print(count,'live nodes, result',total.v,file=stderr)

if __name__=='__main__':main()
