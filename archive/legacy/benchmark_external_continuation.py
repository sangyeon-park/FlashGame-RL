"""Model-only continuation with the same eight-action commitment as the client.

No game is launched. Replays no stored actions: all actions come from Planner.
The verified engine prefix is compared, not used to choose actions.
"""
import argparse
import csv
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import time

from external_planner import Planner, advance, decode_number, encode_number

ROOT=Path(__file__).resolve().parent
DEFAULT_RUN=ROOT/'measurements/external_planner/20260921_192922_804062'


def benchmark(reference,steps,seed_last_request=False):
    meta=json.loads((reference/'run.json').read_text())['build_metadata']['resume_diagnostic']
    initial=meta['injected_state'];start=meta['frame']
    state=tuple(float(initial[k]) for k in ('angle_before','velocity_before','outer_before','input_scale'))
    with (reference/'states.csv').open(newline='',encoding='utf-8') as src:
        observed=list(csv.DictReader(src))
    planner=Planner();seed=None
    if seed_last_request:
        seed=json.loads((reference/'planner_stats.json').read_text(encoding='utf-8'))[-1]
        start=seed['frame'];state=tuple(seed['request_state']);prefix=seed['prefix']
        observed=[r for r in observed if int(r['frame'])>=start]
        if not observed or len(prefix)!=8:raise ValueError('seed requires logged overlap and eight committed actions')
        initial=observed[0];current=state;snapshots=[]
        for c in prefix:
            snapshots.append(current);current=advance(current,ord(c)-49)
        if current!=tuple(seed['anchor_state']):raise AssertionError('seed anchor mismatch')
        plan=dict(base=str(start),actions=prefix)
        for i,key in enumerate(('angles','velocities','outers','scales')):
            plan[key]='|'.join(encode_number(s[i]) for s in snapshots)
    else:plan=planner.make_plan(start,state,'')
    frame=start
    xx=float(initial['distance_pixels']);xs=0.;minimum=95.;matched=0;peak=0.;failure=None
    began=time.perf_counter();milestones=[];recent=deque(maxlen=2048)
    while frame<start+steps:
        offset=frame-int(plan['base']);prefix=plan['actions'][offset:offset+8]
        if not prefix:failure='buffer_underflow';break
        # Compute next plan while executing the committed prefix. This model assumes
        # the response arrives by its anchor; real transport timing is NOT simulated.
        try:future=planner.make_plan(frame,state,prefix)
        except ValueError as exc:failure=str(exc);break
        if seed and frame==start and len(planner.previous)!=planner.policy.horizon:
            raise AssertionError('Cannot omit old pending plan unless new horizon is full')
        for c in prefix:
            if frame>=start+steps:break
            index=frame-int(plan['base'])
            expected=tuple(decode_number(plan[k].split('|')[index]) for k in ('angles','velocities','outers','scales'))
            if state!=expected:raise AssertionError('plan_state_mismatch')
            action=ord(c)-49
            recent.append(dict(frame=frame,state_before=state,action=action))
            q=state[3]
            if frame>start:xx+=xs
            xs=(q-.002)*3
            try:state=advance(state,action)
            except ValueError as exc:failure=str(exc);break
            minimum=min(minimum,state[0]+110,80-state[0])
            i=frame-start
            if i<len(observed):
                row=observed[i]
                error=abs(state[0]-float(row['angle_after']));peak=max(peak,error)
                if int(row['frame'])!=frame or int(row['action'])!=action or error>1e-7:
                    raise AssertionError(f'engine_prefix_divergence_at_{frame}')
                matched+=1
            frame+=1
            if (frame-start)%5000==0 or frame==start+steps:
                item=dict(frame=frame-1,safe_updates=frame-start,q_used=q,distance_m=int(xx*3/550),
                          minimum_margin=minimum,compute_seconds=time.perf_counter()-began)
                milestones.append(item);print(json.dumps(item),flush=True)
        if failure:break
        plan=future
    return dict(verdict='PASS_model_budget' if frame==start+steps else 'MODEL_stopped',
        start_frame=start,planned_updates=steps,safe_updates=frame-start,last_safe_frame=frame-1,
        source_run=str(reference),seed_last_request=seed_last_request,
        seed_qualification='First eight actions committed by verified engine; first new search has full horizon and therefore cannot lose to an older shorter suffix.' if seed else None,
        final_state_before_next_update=state,minimum_margin=minimum,failure=failure,
        engine_prefix_compared=matched,engine_prefix_available=len(observed),peak_prefix_angle_error=peak,
        final_distance_m=int(xx*3/550),compute_seconds=time.perf_counter()-began,milestones=milestones,
        recent_transitions=list(recent),
        note='Model only beyond the compared prefix. Assumes responses arrive by the eight-update anchor. Not infinite survival or a from-start record.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run',type=Path,default=DEFAULT_RUN)
    p.add_argument('--steps',type=int,default=43668)
    p.add_argument('--seed-last-request',action='store_true')
    args=p.parse_args()
    if args.steps<1:p.error('steps must be positive')
    result=benchmark(args.reference_run,args.steps,args.seed_last_request)
    folder=ROOT/'measurements/external_continuation_model'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    path=folder/'summary.json';path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='recent_transitions'},indent=2));print('Result:',path)
    return 0 if result['verdict']=='PASS_model_budget' else 1


if __name__=='__main__':raise SystemExit(main())
