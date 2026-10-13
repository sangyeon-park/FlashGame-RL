"""User-run asynchronous feedback diagnostic. --build-only never runs the game."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import secrets
import subprocess
import sys
import threading

from external_planner import Planner, server_for

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'measurements/runs/20260920_232532_182489/states.csv'
SWF=ROOT/'emulator/bird_external_planner_wrap_resume.swf'


def analyze(folder):
    meta=json.loads((folder/'run.json').read_text(encoding='utf-8'))['build_metadata']
    resume=meta['resume_diagnostic'];start=resume['frame'];steps=resume['steps']
    with (folder/'states.csv').open(encoding='utf-8',newline='') as src:
        rows=list(csv.DictReader(src))
    valid=bool(rows) and all(int(r['frame'])==start+i and r['episode']==rows[0]['episode'] for i,r in enumerate(rows))
    safe=sum(r['going']=='yes' and -110<=float(r['angle_after'])<=80 for r in rows)
    raw=(folder/'ruffle.log').read_text(encoding='utf-8')
    errors=[line.split('STORK_NET_ERROR,',1)[1] for line in raw.splitlines() if 'STORK_NET_ERROR,' in line]
    complete=f'STORK_TEST_DONE,yes,{start+steps-1}' in raw
    passed=valid and complete and len(rows)==steps and safe==steps and not errors
    stamps=[int(r['wall_ms']) for r in rows]
    gaps=[b-a for a,b in zip(stamps,stamps[1:])]
    hz=(len(rows)-1)*1000/(stamps[-1]-stamps[0]) if len(rows)>1 and stamps[-1]>stamps[0] else None
    stats=json.loads((folder/'planner_stats.json').read_text(encoding='utf-8'))
    costs=[r['plan_ms'] for r in stats]
    milestones=[]
    for target in (446.,634.,720.,806.):
        reached=next((r for r in rows if float(r['input_scale'])>=target and r['going']=='yes'
                      and -110<=float(r['angle_after'])<=80),None)
        if reached:
            milestones.append(dict(q_target=target,frame=int(reached['frame']),
                distance_m=int(reached['distance_m']),wall_ms=int(reached['wall_ms'])))
    margins=[min(float(r['angle_after'])+110,80-float(r['angle_after'])) for r in rows if r['going']=='yes']
    return dict(verdict='PASS_external_feedback' if passed else 'FAILED_or_incomplete',
        run_kind='injected_state_async_feedback_NOT_distance_record',
        planned_updates=steps,observed_updates=len(rows),safe_updates=safe,continuous_log=valid,
        completion_marker=complete,network_errors=errors,rejected_plans=raw.count('STORK_NET_REJECT,'),
        external_protocol=meta.get('external_protocol','legacy_decimal_pair'),
        adaptive_recovery=meta.get('adaptive_recovery',False),
        mismatch_details=[line.split('STORK_NET_MISMATCH,',1)[1] for line in raw.splitlines() if 'STORK_NET_MISMATCH,' in line],
        physics_updates_per_second_excluding_startup=hz,
        maximum_update_gap_ms=max(gaps) if gaps else None,
        planning_requests=len(costs),planning_ms_mean=sum(costs)/len(costs) if costs else None,
        planning_ms_max=max(costs) if costs else None,
        q_milestones=milestones,minimum_observed_angle_margin=min(margins) if margins else None,
        final_row=rows[-1] if rows else None,
        note='PASS means finite survival only, not a real-time performance, infinite-survival, or from-start record certificate.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-only',action='store_true')
    p.add_argument('--steps',type=int,default=180)
    p.add_argument('--analyze',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--adaptive-recovery',action='store_true')
    args=p.parse_args()
    if args.steps<1:p.error('steps must be positive')
    if args.analyze:folder=args.analyze
    else:
        build_args=[sys.executable,str(ROOT/'build_feedback_autopilot.py'),'--external-planner',
                    '--resume-steps',str(args.steps)]
        if args.checkpoint:build_args+=['--resume-checkpoint',str(args.checkpoint)]
        else:build_args+=['--resume-log',str(SOURCE),'--resume-frame','178838']
        if args.adaptive_recovery:build_args+=['--adaptive-recovery']
        subprocess.run(build_args,check=True)
        if args.build_only:return 0
        folder=ROOT/'measurements/external_planner'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        planner=Planner(adaptive_recovery=args.adaptive_recovery);token=secrets.token_hex(24);server=server_for(planner,token)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        print('Async Python planner. Close previous test windows first. Space twice to start.',flush=True)
        try:
            subprocess.run([sys.executable,str(ROOT/'launch_logged_autopilot.py'),'--swf',str(SWF),
                '--log-dir',str(folder),f'--ruffle-arg=-PstorkPort={server.server_port}',
                f'--ruffle-arg=-PstorkToken={token}'],check=True)
        finally:
            server.shutdown();server.server_close();worker.join(timeout=2)
            if folder.exists():
                (folder/'planner_stats.json').write_text(json.dumps(planner.stats,indent=2),encoding='utf-8')
    result=analyze(folder)
    (folder/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Result:',folder/'summary.json')
    return 0 if result['verdict'].startswith('PASS') else 1


if __name__=='__main__':raise SystemExit(main())
