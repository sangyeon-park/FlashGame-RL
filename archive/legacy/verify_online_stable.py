"""User-run real-engine test of state-feedback MPC, never prerecorded actions."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from online_stable_controller import StableController

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'measurements/runs/20260920_232532_182489/states.csv'
SWF=ROOT/'emulator/bird_online_stable_h256_w64_wrap_resume.swf'


def analyze(folder):
    meta=json.loads((folder/'run.json').read_text(encoding='utf-8'))['build_metadata']
    resume=meta['resume_diagnostic'];start=resume['frame'];steps=resume['steps']
    with (folder/'states.csv').open(encoding='utf-8',newline='') as source:
        rows=list(csv.DictReader(source))
    valid=bool(rows) and all(int(r['frame'])==start+i and r['episode']==rows[0]['episode'] for i,r in enumerate(rows))
    safe=sum(r['going']=='yes' and -110<=float(r['angle_after'])<=80 for r in rows)
    raw=(folder/'ruffle.log').read_text(encoding='utf-8')
    complete='STORK_TEST_DONE,' in raw
    survived=valid and complete and len(rows)==steps and safe==steps
    costs=[];depths=[]
    for line in raw.splitlines():
        if 'STORK_PLAN,' in line:
            values=line.split('STORK_PLAN,',1)[1].strip().split(',')
            if len(values)==4:costs.append(float(values[1]));depths.append(int(values[2]))
    # Port consistency sample; pending plans are recomputed from the actual states.
    policy=StableController(256,64,retain_plan=True)
    mismatches=[];checked=0
    for r in rows[:32]:
        if not -110<=float(r['angle_before'])<=80:break
        action=policy.act(*[float(r[k]) for k in ('angle_before','velocity_before','outer_before','input_scale')])
        checked+=1
        if action!=int(r['action']):mismatches.append(dict(frame=int(r['frame']),python=action,engine=int(r['action'])))
    return dict(verdict='PASS_online_feedback_survived' if survived else 'FAILED_or_incomplete',
        run_kind='injected_state_ONLINE_FEEDBACK_not_recorded_action_replay',planned_updates=steps,
        observed_updates=len(rows),safe_updates=safe,continuous_log=valid,completion_marker=complete,
        action_port_checked_first_updates=checked,action_port_mismatches=mismatches,
        planning_ms_sample_mean=float(np.mean(costs)) if costs else None,
        planning_ms_sample_max=max(costs) if costs else None,
        minimum_sampled_plan_depth=min(depths) if depths else None,
        final_row=rows[-1] if rows else None,
        robust_region_certified=False,from_start_distance_record=False,
        note='Survival test only. First 32 actions checked against Python; remaining port decisions not cross-checked.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--build-only',action='store_true')
    p.add_argument('--steps',type=int,default=1163)
    p.add_argument('--analyze',type=Path)
    args=p.parse_args()
    if args.steps<1:p.error('steps must be positive')
    if args.analyze:folder=args.analyze
    else:
        subprocess.run([sys.executable,str(ROOT/'build_feedback_autopilot.py'),'--stable-online',
            '--resume-log',str(SOURCE),'--resume-frame','178838','--resume-steps',str(args.steps)],check=True)
        if args.build_only:return 0
        folder=ROOT/'measurements/online_stable_engine'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        print('Online planning can be much slower than playback. Space to prepare, then Space to start.',flush=True)
        subprocess.run([sys.executable,str(ROOT/'launch_logged_autopilot.py'),'--swf',str(SWF),
                        '--log-dir',str(folder)],check=True)
    result=analyze(folder)
    (folder/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Result:',folder/'summary.json')
    return 0 if result['verdict'].startswith('PASS') and not result['action_port_mismatches'] else 1


if __name__=='__main__':raise SystemExit(main())
