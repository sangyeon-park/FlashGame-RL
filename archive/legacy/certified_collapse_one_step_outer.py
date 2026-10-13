"""Exact one-step outer grid at q=360*k, with complete cell classification.

At these instants all three actions have the same normalized next angle.
For a rectangular cell, the raw angle spans an exact interval; intersecting
that interval with any safe 360-shifted interval is necessary and sufficient
for some point in the cell to survive one update.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from certified_outer_reachability import Grid,ceil
from continue_exact_prefix import state_from_endpoint,fast_pair


def cell_can_survive(grid,cell,q):
    q=F(q)
    if q<=0 or q%360:
        raise ValueError('q must be a positive multiple of 360')
    xlo,xhi=grid.bounds(cell[0]);ylo,yhi=grid.bounds(cell[1])
    coefficient=2+q/300
    raw_lo=coefficient*ylo-xhi
    raw_hi=coefficient*yhi-xlo
    return ceil((raw_lo-80)/360)<=(raw_hi+110)//360


def build(q,step):
    grid=Grid(step);q=F(q)
    retained=[(i,j) for i in range(grid.size)
              for j in range(grid.size)
              if cell_can_survive(grid,(i,j),q)]
    return dict(kind='exact_collapse_one_step_outer_v1',
        q=str(q),step=str(grid.step),
        retained_cells=[list(cell) for cell in retained],
        scope='one-step complete outer classification at q=360*k')


def verify(certificate):
    if certificate.get('kind')!='exact_collapse_one_step_outer_v1':
        raise ValueError('wrong certificate kind')
    grid=Grid(certificate['step']);q=F(certificate['q'])
    retained={tuple(cell) for cell in certificate['retained_cells']}
    if len(retained)!=len(certificate['retained_cells']):
        return dict(ok=False,reason='duplicate_cells')
    universe=grid.all_cells()
    if not retained<=universe:
        return dict(ok=False,reason='out_of_grid_cell')
    for cell in universe:
        if cell_can_survive(grid,cell,q)!=(cell in retained):
            return dict(ok=False,reason='wrong_cell_classification',cell=list(cell))
    return dict(ok=True,q=str(q),step=str(grid.step),
        retained_cells=len(retained),total_cells=len(universe),
        excluded_cells=len(universe-retained),
        exact_one_step_classification=True,
        global_true_start_extinction_proven=False)


def inspect_reached_point(certificate,source):
    q=F(certificate['q'])
    frame=q*500-500
    if frame.denominator!=1:
        raise ValueError('q is not an update time')
    before=int(frame)-1
    if source['horizon']<before:
        raise ValueError('source prefix ends before collapse')
    state=state_from_endpoint(source)
    for action in reversed(source['actions'][before:]):
        state.rewind(action)
    grid=Grid(certificate['step']);retained={tuple(c) for c in certificate['retained_cells']}
    def containing(value):
        result=[]
        for i in range(grid.size):
            lo,hi=grid.bounds(i)
            if (lo.numerator*state.denominator<=value*lo.denominator and
                    value*hi.denominator<=hi.numerator*state.denominator):
                result.append(i)
        return result
    cells={(i,j) for i in containing(state.previous)
           for j in containing(state.current)}
    return dict(frame=before,pair_approx=fast_pair(state),
        containing_cells=[list(c) for c in sorted(cells)],
        all_containing_cells_retained=cells<=retained)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q',required=True)
    parser.add_argument('--step',default='1')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    certificate=build(F(args.q),args.step)
    verdict=verify(certificate)
    if not verdict['ok']:raise RuntimeError(verdict)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    result=dict(verification=verdict,output=str(args.output))
    if args.source:
        source=json.loads(args.source.read_text(encoding='utf-8'))
        result['reached_point']=inspect_reached_point(certificate,source)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
