"""Build and independently verify a dynamics-aligned finite Markov tube.

The tiny initial polygon is propagated by the exact affine branch instead of
being boxed after every update.  This demonstrates the certificate pipeline;
no finite horizon produced here is an infinite-survival proof.
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from analyze_infinite_survival import angle_pair_transition
from certified_markov import (ConvexPolygon,affine_wrapped_pieces,
                              safe_polygon,verify_finite_markov_tube)


OUT=Path('measurements/infinite_survival')


def choose_nominal_action(previous,current,q):
    candidates=[]
    for action in (-1,0,1):
        following=angle_pair_transition(previous,current,q,action)
        if F(-110)<=following<=F(80):
            margin=min(following+110,80-following)
            candidates.append((margin,-abs(following),-abs(action),action,following))
    if not candidates:raise ValueError('nominal greedy policy has no safe action')
    *_,action,following=max(candidates)
    return action,following


def polygon_record(polygon):
    return {'vertices':[[str(x),str(y)] for x,y in polygon.vertices]}


def build(horizon,epsilon_power):
    if horizon<1:raise ValueError('horizon must be positive')
    if epsilon_power<1:raise ValueError('epsilon power must be positive')
    epsilon=F(1,10**epsilon_power)
    polygon=ConvexPolygon.rectangle(F(-1)-epsilon,F(-1)+epsilon,
                                    -epsilon,epsilon)
    cells=[polygon_record(polygon)];edges=[]
    previous,current=F(-1),F(0);minimum_margin=F(80)
    for frame in range(horizon):
        q=F(501+frame,500)
        action,following=choose_nominal_action(previous,current,q)
        pieces=affine_wrapped_pieces(polygon,q,action)
        if len(pieces)!=1:
            raise ValueError(f'polygon crosses a wrap seam at frame {frame}')
        _,domain,image=pieces[0]
        if domain.vertices!=polygon.vertices:
            raise AssertionError('single wrap branch unexpectedly clipped the source')
        if not safe_polygon(image):
            raise ValueError(f'polygon leaves the safe square at frame {frame}')
        cells.append(polygon_record(image))
        edges.append({'source':frame,'q':str(q),'action':action,
                      'targets':[frame+1]})
        minimum_margin=min(minimum_margin,following+110,80-following)
        previous,current=current,following;polygon=image
    return {
        'description':'exact finite dynamics-aligned Markov tube from true start neighborhood',
        'scope':'finite certificate only; does not prove unlimited play',
        'horizon':horizon,
        'q0':str(F(501,500)),
        'initial_pair':['-1','0'],
        'layer_sizes':[1]*(horizon+1),
        'epsilon':str(epsilon),
        'nominal_final_pair':[str(previous),str(current)],
        'nominal_minimum_margin':str(minimum_margin),
        'cells':cells,
        'edges':edges,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon',type=int,default=64)
    parser.add_argument('--epsilon-power',type=int,default=100)
    args=parser.parse_args()
    certificate=build(args.horizon,args.epsilon_power)
    result=verify_finite_markov_tube(certificate)
    if not result['ok']:raise RuntimeError(result)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/f'finite_markov_tube_{args.horizon}.json'
    path.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    report={
        'certificate':str(path),
        'horizon':args.horizon,
        'epsilon':certificate['epsilon'],
        'nominal_minimum_margin':certificate['nominal_minimum_margin'],
        'verification':result,
        'infinite_survival_proven':False,
    }
    report_path=OUT/f'finite_markov_tube_{args.horizon}_verification.json'
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Report:',report_path)


if __name__=='__main__':main()
