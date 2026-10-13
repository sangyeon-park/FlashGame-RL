"""Compare exact finite viability tubes around q=360*k control collapse."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from build_branching_markov_tube import build
from certified_markov import verify_finite_markov_tube


OUT=Path('measurements/infinite_survival')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--multipliers',default='1,2,4,8')
    parser.add_argument('--half-frames',type=int,default=4)
    parser.add_argument('--width',type=int,default=32)
    args=parser.parse_args()
    multipliers=[int(value) for value in args.multipliers.split(',')]
    if any(value<1 for value in multipliers) or args.half_frames<1:
        parser.error('positive multipliers and half-frames required')
    horizon=2*args.half_frames+1;records=[]
    for multiplier in multipliers:
        q0=F(360*multiplier)-F(args.half_frames,500)
        certificate,metrics=build(horizon,args.width,q0,(F(0),F(0)))
        verification=verify_finite_markov_tube(certificate)
        if not verification['ok']:raise RuntimeError(verification)
        records.append({
            'k':multiplier,'q0':str(q0),'q_last':str(q0+F(horizon-1,500)),
            'horizon':horizon,
            'contains_exact_collapse_update':True,
            'layer_sizes':metrics['layer_sizes'],
            'zero_pair_certified':metrics['true_start_certified'],
            'largest_zero_pair_area_approx':metrics['largest_true_start_area_approx'],
            'zero_pair_edge_distance_approx':metrics['largest_true_start_edge_distance_approx'],
            'verified_cells':verification['cells'],'verified_edges':verification['edges'],
        })
    report={
        'model':'exact rational angle-pair map',
        'window':f'{args.half_frames} frames before through {args.half_frames} frames after q=360*k',
        'width':args.width,'records':records,
        'interpretation':(
            'These are finite local bridge certificates around the known zero '
            'equilibrium.  They do not establish reachability from the true start '
            'or an all-k inductive rule.'),
        'infinite_survival_proven':False,
    }
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'collapse_window_comparison.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));print('Report:',path)


if __name__=='__main__':main()
