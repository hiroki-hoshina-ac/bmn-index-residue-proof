"""Sector sum for a trial angular contour at U(3), CP² degree <= 5.

Inputs are exact rotations (product one) and mass, away from pole collisions.
The rank-one angular prescription is empirical. Its rank-two use here is
a specified test contour. No BM coefficient data enter this evaluation.
"""
from fractions import Fraction as Q
from kkkl_rank_one_faces import contributions
from kkkl_partial_flux_faces import compute
from kkkl_zero_flux_one_box import one_box


def sectors(rot,m,d):
    if not 0 <= d <= 5:
        raise ValueError('the pole enumeration only covers degrees 0 through 5')
    v=contributions(rot,m,2,d,True)
    # Origin is shared by both adjacent-root faces.
    out={'vacuum_origin':v.get(0,0),
         'vacuum_faces':2*sum(value for point,value in v.items() if point)}
    if d>=1:
        out['mixed_pair']=2*m*sum(contributions(rot,m,0,d-1,True).values())
    if d>=3:
        out.update({'partial_'+key:value for key,value in compute(rot,m,d-3).items()})
    if d==4:
        out['zero_flux']=-m**4
    if d==5:
        out['zero_flux']=m**4*one_box(rot,m,3)
    return out


def bracket(rot,m,d):
    return sum(sectors(rot,m,d).values())


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('degree',type=int)
    p.add_argument('--rot',type=Q,nargs=2,default=(Q(2),Q(7)))
    p.add_argument('--mass',type=Q,default=Q(19))
    args=p.parse_args()
    a,b=args.rot
    for sector,value in sectors((a,b,1/(a*b)),args.mass,args.degree).items():
        print(sector,value)
