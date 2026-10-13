"""Certify a finite, fixed-action local tube around an exact rational seed.

A decimal value transcribed from a floating-point model trace becomes a chosen
rational seed, not a proof that the true game start can reach that seed.
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from build_backward_markov_tube import polygon_area, point_edge_distance
from build_finite_markov_tube import polygon_record
from certified_markov import (ConvexPolygon, contains_point, preimage_on_branch,
                              verify_finite_markov_tube)


def wrap(raw):
    turns=(raw+180)//360
    return raw-360*turns, turns


def build_from_actions(initial, q0, actions):
    initial=tuple(map(F,initial));q0=F(q0);actions=tuple(actions)
    if (len(initial)!=2 or not actions or q0<=0 or
            any(action not in (-1,0,1) for action in actions)):
        raise ValueError('invalid seed, q0 or action sequence')
    states=[initial];turns=[]
    for frame,action in enumerate(actions):
        previous,current=states[-1];q=q0+F(frame,500)
        following,turn=wrap((2+q/300)*current-previous+action*q)
        if not -110<=following<=80:
            raise ValueError(f'nominal seed leaves safety at step {frame}')
        states.append((current,following));turns.append(turn)
    cells=[None]*(len(actions)+1)
    cells[-1]=ConvexPolygon.rectangle(-110,80,-110,80)
    for frame in range(len(actions)-1,-1,-1):
        cells[frame]=preimage_on_branch(
            cells[frame+1],q0+F(frame,500),actions[frame],turns[frame])
        if cells[frame] is None or not contains_point(cells[frame],states[frame]):
            raise ValueError(f'no seed-containing backward cell at step {frame}')
    certificate=dict(
        description='finite fixed-action maximal backward tube around rational seed',
        scope='finite local inner certificate; seed reachability is separate',
        horizon=len(actions),q0=str(q0),
        initial_pair=[str(value) for value in initial],
        layer_sizes=[1]*(len(actions)+1),
        cells=[polygon_record(cell) for cell in cells],
        edges=[dict(source=frame,q=str(q0+F(frame,500)),
                    action=action,targets=[frame+1])
               for frame,action in enumerate(actions)])
    metrics=dict(start_area_exact=str(polygon_area(cells[0])),
        start_area_approx=float(polygon_area(cells[0])),
        seed_edge_distance_approx=point_edge_distance(cells[0],initial),
        final_pair=[str(value) for value in states[-1]])
    return certificate,metrics


def seed_from_collapse_trace(report,frame,horizon):
    rows={row['frame']:row for row in report['collapse_trace']['rows']}
    if frame-1 not in rows or any(frame+offset not in rows
                                  for offset in range(horizon)):
        raise ValueError('trace must cover preceding frame and all actions')
    previous=rows[frame-1]['state_before'][0]
    current=rows[frame]['state_before'][0]
    initial=F(str(previous)),F(str(current))
    actions=[rows[frame+offset]['action'] for offset in range(horizon)]
    return initial,F(500+frame,500),actions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('--frame',type=int,required=True)
    parser.add_argument('--horizon',type=int,default=9)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.horizon<1:parser.error('positive horizon required')
    report=json.loads(args.summary.read_text(encoding='utf-8'))
    initial,q0,actions=seed_from_collapse_trace(report,args.frame,args.horizon)
    certificate,metrics=build_from_actions(initial,q0,actions)
    verification=verify_finite_markov_tube(certificate)
    if not verification['ok']:raise RuntimeError(verification)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    print(json.dumps(dict(metrics=metrics,verification=verification,
        certificate=str(args.output),
        qualification='Rationalized model seed is not proven reachable from the true start.'),
        indent=2))


if __name__=='__main__':main()
