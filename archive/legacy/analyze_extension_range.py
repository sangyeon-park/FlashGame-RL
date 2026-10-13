"""Audit the chained model extensions and separate evidence from upper bounds."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPORTS=[
    ROOT/'measurements/adaptive_recovery_model/20260922_195114_602664/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_200542_271295/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_201246_550499/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_202334_629204/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_203225_472165/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_225845_114133/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_230629_134820/summary.json',
]
START_FRAME=359473
START_DISTANCE_M=2120387.0
FRAME_LIMIT=100_000_000
Q_STEP=.002


def distance_delta(q0,n):
    q_last=q0+Q_STEP*(n-1)
    return 9/550*n*(q0+q_last)/2


def projection(current_q,current_frame,current_distance,target_q):
    updates=round((target_q-current_q)/Q_STEP)
    return dict(q=target_q,frame=current_frame+updates,
                estimated_distance_m=current_distance+distance_delta(current_q,updates),
                ideal_33ms_total_hours=(current_frame+updates)*.033/3600)


def main():
    reports=[json.loads(path.read_text(encoding='utf-8')) for path in REPORTS]
    frame=START_FRAME;state=tuple(reports[0]['initial_state']);distance=START_DISTANCE_M
    minimum_margin=190.;maximum_plan_ms=0.;total_updates=0
    seams=[]
    for path,report in zip(REPORTS,reports):
        if report['status']!='target_reached' or report['failure'] is not None:
            raise ValueError(f'Unsuccessful segment: {path}')
        if report['start_frame']!=frame or tuple(report['initial_state'])!=state:
            raise ValueError(f'Broken checkpoint seam: {path}')
        n=report['safe_updates'];distance+=distance_delta(state[3],n)
        total_updates+=n;frame=report['last_safe_frame']+1
        state=tuple(report['final_state_before_next_update'])
        minimum_margin=min(minimum_margin,report['minimum_margin'])
        maximum_plan_ms=max(maximum_plan_ms,report['plan_ms_max'])
        seams.append(dict(report=str(path.relative_to(ROOT)),end_frame=frame-1,
                          q_before_next=state[3],estimated_distance_m=distance))

    q=state[3]
    cycle=int(q//360)
    guaranteed_end_q=cycle*360+274
    next_boundary_q=(cycle+1)*360
    next_guaranteed_start_q=(cycle+1)*360+86
    frame_cap_q=1+Q_STEP*FRAME_LIMIT
    # Score approximation from the game's xs=3*q and metres=3*xx/550.
    cap_distance=9/550*(FRAME_LIMIT+Q_STEP*FRAME_LIMIT*(FRAME_LIMIT+1)/2)
    result=dict(
        verified_chain=dict(start_frame=START_FRAME,end_frame=frame-1,
            safe_updates=total_updates,q_before_next=q,
            estimated_distance_m=distance,minimum_margin=minimum_margin,
            maximum_plan_ms=maximum_plan_ms,seams=seams,
            actual_engine_verified=False),
        range_classification=dict(
            online_policy_model_verified_through_q=q,
            conditional_one_step_control_interval_end_q=guaranteed_end_q,
            next_unverified_vulnerable_boundary_q=next_boundary_q,
            next_conditional_safe_interval_start_q=next_guaranteed_start_q,
            projections=dict(
                conditional_interval_end=projection(q,frame,distance,guaranteed_end_q),
                next_vulnerable_boundary=projection(q,frame,distance,next_boundary_q),
                next_safe_interval_start=projection(q,frame,distance,next_guaranteed_start_q))),
        implementation_ceiling_not_survival_proof=dict(
            request_frame_limit=FRAME_LIMIT,q_at_frame_limit=frame_cap_q,
            approximate_distance_m_at_frame_limit=cap_distance,
            ideal_33ms_days=FRAME_LIMIT*.033/86400),
        interpretation=(
            'The verified chain is finite exact-model evidence. The conditional interval uses '
            'the existing one-step controllability result. The implementation ceiling only '
            'describes accepted numeric/request ranges and does not prove a survivable path.'),
    )
    out=ROOT/'measurements/adaptive_recovery_model/extension_range_analysis.json'
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Result:',out)


if __name__=='__main__':main()
