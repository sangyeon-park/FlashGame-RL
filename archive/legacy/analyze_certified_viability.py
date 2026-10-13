"""Run small, reproducible exact-certificate diagnostics.

This is a development report, not an infinity claim.  It records what the
current independent verifiers can prove and, equally importantly, where the
coarse axis-aligned abstraction loses the true trajectory.
"""
import json
from fractions import Fraction as F
from pathlib import Path

from certified_markov import verify_markov_certificate
from certified_viability import (LEFT,UniformGrid,backward_finite_horizon,
                                  frozen_invariant)


OUT=Path('measurements/infinite_survival')


def cells_containing(grid,x,y):
    result=[]
    for i in range(grid.size):
        xi=grid.interval(i)
        if not xi.lo<=x<=xi.hi:continue
        for j in range(grid.size):
            yj=grid.interval(j)
            if yj.lo<=y<=yj.hi:result.append((i,j))
    return result


def varying_grid_record(horizon,step=10):
    result=backward_finite_horizon(F(501,500),horizon,step)
    start_cells=cells_containing(result['grid'],F(-1),F(0))
    certified=sorted(cell for cell in start_cells if cell in result['viable'])
    return dict(horizon=horizon,step_degrees=step,
                viable_cells_at_start=len(result['viable']),
                viable_counts=result['viable_counts'],
                true_start_intersecting_cells=[list(cell) for cell in start_cells],
                true_start_certified_cells=[list(cell) for cell in certified],
                true_start_neighborhood_certified=bool(certified))


def frozen_record(q,step=10):
    result=frozen_invariant(q,step)
    return dict(q=str(q),step_degrees=step,converged=result['converged'],
                invariant_cells=len(result['viable']),
                elimination_counts=result['viable_counts'])


def smoke_certificate():
    # Deliberately simple exact edge used to prove the data-only verifier and
    # serialization route.  It is not claimed to be invariant.
    return {
        'description':'one exact Markov edge; verifier smoke certificate only',
        'cells':[
            {'vertices':[['-1','-1'],['1','-1'],['1','1'],['-1','1']]},
            {'vertices':[[str(LEFT),str(LEFT)],['80',str(LEFT)],
                         ['80','80'],[str(LEFT),'80']]},
        ],
        'edges':[{'source':0,'q':'90','action':0,'targets':[1]}],
    }


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    certificate=smoke_certificate()
    certificate_path=OUT/'markov_edge_smoke_certificate.json'
    certificate_path.write_text(json.dumps(certificate,indent=2),encoding='utf-8')
    markov_result=verify_markov_certificate(certificate)

    report={
        'model':('b_next=wrap360((2+q/300)*b_current-b_previous+a*q), '
                 'safe square [-110,80]^2'),
        'arithmetic':'fractions.Fraction only; no sampling or floating point',
        'varying_q_from_true_start':[
            varying_grid_record(2),
            varying_grid_record(4),
        ],
        'frozen_q_diagnostics':[
            frozen_record(F(90)),
            frozen_record(F(360)),
        ],
        'portable_markov_verifier':markov_result,
        'certificate_file':str(certificate_path),
        'interpretation':(
            'The exact verifiers work.  A 10-degree axis-aligned grid certifies '
            'a true-start neighborhood for two varying-q updates but loses it by '
            'four updates.  This is conservative wrapping/shape expansion, not a '
            'proof of physical failure.  Frozen-q sets are diagnostics only.'),
        'infinite_survival_proven':False,
        'next_required_certificate':(
            'time-indexed, dynamics-aligned convex cells plus an all-k inductive '
            'rule across every q=360*k control-collapse window'),
    }
    report_path=OUT/'certified_viability_development.json'
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Report:',report_path)


if __name__=='__main__':main()
