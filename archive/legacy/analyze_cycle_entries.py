"""Compare model-only collapse traces with exact local zero-bridge candidates.

This is candidate discovery.  Converting recorded floating-point b/v values
to Fractions does not make the logged state an exact-rational reachable state.
"""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from build_branching_markov_tube import build
from certified_markov import contains_point, polygon_from_record
from search_survival_path import normalize_rotation


def examine(report, half_frames=4, width=32):
    if half_frames < 1 or width < 1:
        raise ValueError('positive half_frames and width required')
    rows=report['collapse_trace']['rows']
    records=[]
    for multiplier in sorted({row['k'] for row in rows}):
        q0=F(360*multiplier)-F(half_frames,500)
        local=[row for row in rows if row['k']==multiplier]
        row=min(local,key=lambda item:abs(item['q']-float(q0)))
        if abs(row['q']-float(q0))>0.001:
            records.append(dict(k=multiplier,q0=str(q0),status='no_matching_frame'))
            continue
        b,v,_,_=row['state_before']
        previous=normalize_rotation(b-v)
        approximate_pair=(F(str(previous)),F(str(b)))
        certificate,metrics=build(2*half_frames+1,width,q0,(F(0),F(0)))
        start_cells=certificate['cells'][:certificate['layer_sizes'][0]]
        records.append(dict(k=multiplier,q0=str(q0),frame=row['frame'],
            recorded_q=row['q'],approximate_previous_angle=previous,
            approximate_current_angle=b,
            in_zero_centered_local_tube=any(contains_point(
                polygon_from_record(cell),approximate_pair) for cell in start_cells),
            zero_tube_cells=len(start_cells),
            zero_tube_area_approx=metrics['largest_true_start_area_approx']))
    return dict(records=records,
        full_control_gap_updates=86000,
        local_tube_updates=2*half_frames+1,
        qualification=('Logged states are floating-point candidate data only. '
            'The zero-centered tube is a finite local inner certificate, '
            'and membership of an approximate logged point proves neither '
            'exact reachability nor an all-cycle bridge.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('--half-frames',type=int,default=4)
    parser.add_argument('--width',type=int,default=32)
    args=parser.parse_args()
    report=json.loads(args.summary.read_text(encoding='utf-8'))
    print(json.dumps(examine(report,args.half_frames,args.width),indent=2))


if __name__=='__main__':main()
