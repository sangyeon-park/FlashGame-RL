"""Model-only local online recovery and continuation, no recorded action replay."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from external_planner import (Planner, advance, PLAN_LEAD, RECOVERY_TRIGGER_Q,
                              RECOVERY_END_Q, RECOVERY_WIDTH,
                              RECOVERY_PHASE_START, RECOVERY_PHASE_END)

ROOT=Path(__file__).resolve().parent


def resumable_branch(report):
    """Accept either a seed branch or a completed benchmark summary."""
    if 'final_state_before_next_update' not in report:
        return report
    return {
        'initial_state': report['final_state_before_next_update'],
        'start_frame': report['last_safe_frame']+1,
    }


def collapse_neighborhood(q,half_width):
    """Return the nearby positive 360 multiple, or None."""
    if half_width<=0:return None
    multiplier=round(q/360)
    if multiplier<1 or abs(q-360*multiplier)>half_width:return None
    return multiplier


def run(branch,target_q,trace_collapse_window=0.):
    state=tuple(branch['initial_state']);frame=branch['start_frame'];start=frame
    planner=Planner(adaptive_recovery=True);began=time.perf_counter();failure=None
    plan=planner.make_plan(frame,state,'');minimum=95.;last_q=None;next_report=5000
    collapse_trace=[]
    while last_q is None or last_q<target_q:
        prefix=plan['actions'][frame-int(plan['base']):][:PLAN_LEAD]
        if not prefix:
            failure='buffer_underflow';break
        try:future=planner.make_plan(frame,state,prefix)
        except ValueError as exc:failure=str(exc);break
        for c in prefix:
            before=state;last_q=state[3];action=ord(c)-49
            state=advance(state,action)
            multiplier=collapse_neighborhood(last_q,trace_collapse_window)
            if multiplier is not None:
                collapse_trace.append(dict(frame=frame,k=multiplier,
                    q=last_q,action=action,state_before=list(before),
                    state_after=list(state)))
            frame+=1
            minimum=min(minimum,state[0]+110,80-state[0])
            if last_q>=target_q:break
        plan=future
        if frame-start>=next_report:
            print('safe',frame-start,'q',last_q,flush=True);next_report+=5000
    costs=[r['plan_ms'] for r in planner.stats]
    recovery_costs=[r['plan_ms'] for r in planner.stats if r['width']==RECOVERY_WIDTH]
    result=dict(status='target_reached' if last_q is not None and last_q>=target_q else 'planner_stopped',
        start_frame=start,initial_state=branch['initial_state'],target_q=target_q,last_safe_q=last_q,
        last_safe_frame=frame-1,safe_updates=frame-start,final_state_before_next_update=state,
        failure=failure,minimum_margin=minimum,plan_ms_mean=sum(costs)/len(costs),plan_ms_max=max(costs),
        recovery_plan_ms_max=max(recovery_costs) if recovery_costs else None,
        compute_seconds=time.perf_counter()-began,actual_engine_verified=False,
        qualification=(f'Exact recorded engine state; model continuation assumes timely responses. '
            f'Adaptive width{RECOVERY_WIDTH}/cell1e-7 around every 360-q boundary '
            f'after q={RECOVERY_TRIGGER_Q} (phase [{RECOVERY_PHASE_START},360) or '
            f'[0,{RECOVERY_PHASE_END})), otherwise width64/no dedup; '
            f'async lead{PLAN_LEAD}/buffer64.'))
    if trace_collapse_window>0:
        result['collapse_trace']=dict(half_width_q=trace_collapse_window,
            rows=collapse_trace,qualification=(
                'Floating-point model states for candidate discovery only; '
                'not an exact-rational reachable-prefix certificate.'))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('branch',type=Path)
    p.add_argument('--target-q',type=float,default=806.01)
    p.add_argument('--trace-collapse-window',type=float,default=0.,
                   help='Record model states/actions within this q distance of 360*k')
    args=p.parse_args()
    if not 0<=args.trace_collapse_window<=1:
        p.error('trace-collapse-window must be in [0,1]')
    branch=resumable_branch(json.loads(args.branch.read_text(encoding='utf-8')))
    if not branch['initial_state'][3]<args.target_q<branch['initial_state'][3]+720:
        p.error('Target must be within the next two 360-q cycles')
    result=run(branch,args.target_q,args.trace_collapse_window)
    folder=ROOT/'measurements/adaptive_recovery_model'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True);path=folder/'summary.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    display={key:value for key,value in result.items() if key!='collapse_trace'}
    if 'collapse_trace' in result:
        display['collapse_trace_rows']=len(result['collapse_trace']['rows'])
    print(json.dumps(display,indent=2));print('Result:',path)


if __name__=='__main__':main()
