"""Check exactly where a reached collapse entry lies in an outer grid."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from certified_outer_reachability import Grid,verify_outer_certificate
from continue_exact_prefix import state_from_endpoint,fast_pair


def exact_containment(numerator,denominator,lo,hi):
    return (lo.numerator*denominator <= numerator*lo.denominator and
            numerator*hi.denominator <= hi.numerator*denominator)


def inspect(outer,source):
    verdict=verify_outer_certificate(outer)
    if not verdict['ok']:
        return dict(ok=False,reason='invalid_outer_certificate',details=verdict)
    horizon=outer['horizon']
    state=state_from_endpoint(source)
    for action in reversed(source['actions'][-horizon:]):
        state.rewind(action)
    q=F(501+state.frame,500)
    if q!=F(outer['q0']):
        return dict(ok=False,reason='wrong_entry_time')
    grid=Grid(outer['step'])
    xs=[i for i in range(grid.size) if exact_containment(
        state.previous,state.denominator,*grid.bounds(i))]
    ys=[j for j in range(grid.size) if exact_containment(
        state.current,state.denominator,*grid.bounds(j))]
    cells={(i,j) for i in xs for j in ys}
    retained={tuple(cell) for cell in outer['layers'][0]}
    return dict(ok=True,entry_frame=state.frame,
        entry_pair_approx=fast_pair(state),
        containing_cells=[list(cell) for cell in sorted(cells)],
        all_entry_cells_retained=cells<=retained,
        retained_layer0=len(retained),total_layer0=grid.size**2,
        outer_extinction_proven=verdict['finite_extinction_proven'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outer',type=Path)
    parser.add_argument('source',type=Path)
    args=parser.parse_args()
    result=inspect(json.loads(args.outer.read_text(encoding='utf-8')),
                   json.loads(args.source.read_text(encoding='utf-8')))
    print(json.dumps(result,indent=2))
    if not result['ok']:raise SystemExit(1)


if __name__=='__main__':main()
