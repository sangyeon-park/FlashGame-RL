"""Build the maximal convex backward tube for a nominal fixed action sequence.

For each step this pulls the next safe polygon through the exact inverse affine
map of the nominal wrap branch, then intersects it with the safe square.  The
result is substantially less arbitrary than propagating a hand-chosen epsilon.
It remains a finite, open-loop certificate and therefore is not an infinity
proof or a robust feedback controller.
"""
import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path

from analyze_infinite_survival import angle_pair_transition
from build_finite_markov_tube import choose_nominal_action,polygon_record
from certified_markov import (ConvexPolygon,contains_point,
                              preimage_on_branch,verify_finite_markov_tube)


OUT=Path('measurements/infinite_survival')


def polygon_area(polygon):
    value=sum(x1*y2-y1*x2 for (x1,y1),(x2,y2) in
              zip(polygon.vertices,polygon.vertices[1:]+polygon.vertices[:1]))
    return value/2


def point_edge_distance(polygon,point):
    """Floating presentation metric only; never used for certification."""
    distances=[]
    px,py=map(float,point)
    for (x1,y1),(x2,y2) in zip(polygon.vertices,
                               polygon.vertices[1:]+polygon.vertices[:1]):
        x1,y1,x2,y2=map(float,(x1,y1,x2,y2))
        distances.append(((x2-x1)*(py-y1)-(y2-y1)*(px-x1)) /
                         math.hypot(x2-x1,y2-y1))
    return min(distances)


def nominal_sequence(horizon):
    states=[(F(-1),F(0))];actions=[];turns=[]
    for frame in range(horizon):
        previous,current=states[-1];q=F(501+frame,500)
        action,following=choose_nominal_action(previous,current,q)
        raw=(2+q/300)*current-previous+action*q
        branch=int((raw+180)//360)
        if angle_pair_transition(previous,current,q,action)!=raw-360*branch:
            raise AssertionError('wrap branch mismatch')
        actions.append(action);turns.append(branch)
        states.append((current,following))
    return states,actions,turns


def build(horizon):
    if horizon<1:raise ValueError('horizon must be positive')
    states,actions,turns=nominal_sequence(horizon)
    cells=[None]*(horizon+1)
    cells[horizon]=ConvexPolygon.rectangle(-110,80,-110,80)
    for frame in range(horizon-1,-1,-1):
        q=F(501+frame,500)
        source=preimage_on_branch(cells[frame+1],q,actions[frame],turns[frame])
        if source is None:
            raise ValueError(f'empty predecessor at frame {frame}')
        if not contains_point(source,states[frame]):
            raise ValueError(f'nominal state excluded at frame {frame}')
        cells[frame]=source
    certificate={
        'description':'maximal convex backward tube on nominal wrap branches',
        'scope':'finite fixed-action certificate only; does not prove unlimited play',
        'horizon':horizon,
        'q0':str(F(501,500)),
        'initial_pair':['-1','0'],
        'layer_sizes':[1]*(horizon+1),
        'cells':[polygon_record(cell) for cell in cells],
        'edges':[{'source':frame,'q':str(F(501+frame,500)),
                  'action':actions[frame],'targets':[frame+1]}
                 for frame in range(horizon)],
    }
    start=cells[0]
    metrics={
        'start_vertices':len(start.vertices),
        'start_area_exact':str(polygon_area(start)),
        'start_area_approx':float(polygon_area(start)),
        'true_start_min_edge_distance_approx':point_edge_distance(start,states[0]),
        'nominal_final_pair':[str(value) for value in states[-1]],
        'action_counts':{str(action):actions.count(action) for action in (-1,0,1)},
        'max_abs_wrap_branch':max(map(abs,turns)),
    }
    return certificate,metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon',type=int,default=64)
    args=parser.parse_args()
    certificate,metrics=build(args.horizon)
    verification=verify_finite_markov_tube(certificate)
    if not verification['ok']:raise RuntimeError(verification)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/f'backward_markov_tube_{args.horizon}.json'
    path.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    report={
        'certificate':str(path),'horizon':args.horizon,
        'metrics':metrics,'verification':verification,
        'infinite_survival_proven':False,
        'next_step':('split by alternative actions/wrap branches wherever the '
                     'single nominal predecessor becomes too thin or empty'),
    }
    report_path=OUT/f'backward_markov_tube_{args.horizon}_verification.json'
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Report:',report_path)


if __name__=='__main__':main()
