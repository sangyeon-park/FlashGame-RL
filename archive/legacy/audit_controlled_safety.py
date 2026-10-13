"""Analytic one-step coverage and real-log entry audit; NOT infinite invariance."""
import csv
import json
from pathlib import Path
from fractions import Fraction as F

ROOT=Path(__file__).resolve().parent
LOG=ROOT/'measurements/runs/20260920_232532_182489/states.csv'


def max_gap(q):
    points=sorted(set((F(0),q%360,(-q)%360)))
    return max([points[i+1]-points[i] for i in range(len(points)-1)]+[360+points[0]-points[-1]])


def coverage(q, margin=F(1)):
    # Candidate next angles are z-q,z,z+q modulo 360 for arbitrary z.
    # An arc of length L contains a candidate for EVERY z iff max gap <= L.
    return max_gap(q)<=190-2*margin


def wrap(x):
    x=x%360
    return x-360 if x>180 else x


def audit():
    with LOG.open(encoding='utf-8',newline='') as source:
        rows=list(csv.DictReader(source))
    first,last=None,None
    n=failures=actual_unsafe=0
    worst_best_margin=95.
    worst_actual_margin=95.
    entry_state=None
    for r in rows:
        q=float(r['input_scale'])
        if not 86 <= q%360 <= 274 or r['going']!='yes':continue
        b,v,o=[float(r[k]) for k in ('angle_before','velocity_before','outer_before')]
        candidates=[]
        for a in (-1,0,1):
            nv=v+a*q;nv+=o*q/100
            after=wrap(b+nv)
            candidates.append(min(after+110,80-after))
        best=max(candidates)
        worst_best_margin=min(worst_best_margin,best)
        failures+=int(best<1-1e-7)
        actual=float(r['angle_after'])
        actual_margin=min(actual+110,80-actual)
        worst_actual_margin=min(worst_actual_margin,actual_margin)
        actual_unsafe+=int(actual_margin<0)
        if first is None:
            first=dict(frame=int(r['frame']),distance_m=int(r['distance_m']),q=q)
            entry_state=r
        last=dict(frame=int(r['frame']),distance_m=int(r['distance_m']),q=q)
        n+=1
    meta=json.loads((LOG.parent/'run.json').read_text(encoding='utf-8'))
    contiguous=all(int(r['frame'])==i+1 and r['episode']==rows[0]['episode'] for i,r in enumerate(rows))
    result=dict(theorem='If q_next mod 360 in [86,274], some action puts the next angle in [-109,79] for EVERY current velocity and angle offset.',
        qualification='One-step robust angular margin in ideal arithmetic; NOT closed under q_next=q+0.002, NOT infinite controlled invariance.',
        source_log=str(LOG),from_start_not_injected=not bool(meta.get('build_metadata',{}).get('resume_diagnostic')),
        continuous_from_frame_1=contiguous,initial_state=rows[0],first_covered=first,last_covered=last,
        covered_rows=n,coverage_failures=failures,actual_unsafe_rows_in_band=actual_unsafe,
        minimum_best_action_margin=worst_best_margin,minimum_actual_action_margin=worst_actual_margin,
        entry_state=entry_state,global_invariant_set_found=False)
    out=ROOT/'measurements/infinite_survival/controlled_safety_audit.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('initial_state','entry_state')},indent=2))
    print('Report:',out)


if __name__=='__main__':audit()
