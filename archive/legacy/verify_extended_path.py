"""Replay the saved 300-frame model witness in Ruffle, without corrective feedback."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np

from verify_alternative_path import ROOT, LOG, START, build

REPORT=ROOT/'measurements/branch_extension/start178838_steps300_cap200000_back5_attempts13_beam4096.json'


def analyze(folder, metadata):
    with (folder/'states.csv').open(encoding='utf-8',newline='') as source:
        rows=list(csv.DictReader(source))
    expected=metadata['expected']
    valid=bool(rows) and len(rows)<=len(expected)
    safe_count=0
    peak_angle=peak_velocity=0.
    first_difference=None
    for i,r in enumerate(rows):
        if i>=len(expected):
            valid=False
            break
        p=expected[i]
        valid=valid and int(r['frame'])==p['frame'] and int(r['action'])==metadata['actions'][i] and r['episode']==rows[0]['episode']
        if r['going']!='yes':
            if first_difference is None:first_difference=dict(frame=int(r['frame']),reason='death')
            continue
        b,v=float(r['angle_after']),float(r['velocity_after'])
        if not math.isfinite(b) or not math.isfinite(v):
            valid=False
            continue
        if -110<=b<=80:safe_count+=1
        eb=abs(b-p['angle']);ev=abs(v-p['velocity'])
        peak_angle=max(peak_angle,eb);peak_velocity=max(peak_velocity,ev)
        if max(eb,ev)>.01 and first_difference is None:
            first_difference=dict(frame=int(r['frame']),angle_error=eb,velocity_error=ev)
    complete='STORK_TEST_DONE,' in (folder/'ruffle.log').read_text(encoding='utf-8')
    survived=valid and complete and len(rows)==len(expected) and safe_count==len(expected)
    matched=survived and first_difference is None
    verdict=('PASS_path_survived_and_matched' if matched else
             'SURVIVED_but_model_diverged' if survived else
             'FAILED_path_died_or_left_safe_range' if valid and complete else
             'INCOMPLETE_or_invalid_log')
    return dict(verdict=verdict,run_kind='injected_state_fixed_replay_NOT_distance_record',
                planned_frames=len(expected),observed_rows=len(rows),safe_updates=safe_count,
                survived_all_planned_updates=survived,model_matched_within_0_01=matched,
                first_model_divergence=first_difference,peak_angle_error=peak_angle,
                peak_velocity_error=peak_velocity,final_row=rows[-1] if rows else None,
                note='No feedback corrections or per-frame state resets. Does not establish survival after the endpoint.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--build-only',action='store_true')
    parser.add_argument('--analyze',type=Path,help='Reanalyze an existing run without launching or rebuilding')
    parser.add_argument('--bridge-dir',type=Path,help='Replay actions.npy from a saved vulnerable-bridge search')
    parser.add_argument('--max-frames',type=int,default=0,help='0: whole witness; otherwise test only this prefix')
    args=parser.parse_args()
    if args.analyze:
        folder=args.analyze
        metadata=json.loads((folder/'run.json').read_text(encoding='utf-8'))['build_metadata']
    else:
        report_path=args.bridge_dir/'result.json' if args.bridge_dir else REPORT
        report=json.loads(report_path.read_text(encoding='utf-8'))
        if args.bridge_dir:
            if report['start_frame']!=START:raise ValueError('Bridge start differs from supported recorded state')
            with LOG.open(encoding='utf-8',newline='') as src:
                actual=next(r for r in csv.DictReader(src) if int(r['frame'])==START)
            if actual!=report['injected_state']:raise ValueError('Recorded state mismatch')
            actions=np.load(args.bridge_dir/'actions.npy',allow_pickle=False).tolist()
        else:
            if hashlib.sha256(LOG.read_bytes()).hexdigest()!=report['source_sha256']:
                raise ValueError('Source log differs from the search input')
            witness=report['results'][-1]
            if witness['start_frame']!=START or len(witness['actions'])!=300:
                raise ValueError('Expected the saved 300-frame witness at frame 178838')
            actions=witness['actions']
        if args.max_frames<0:parser.error('--max-frames must be nonnegative')
        if args.max_frames:actions=actions[:args.max_frames]
        swf,metadata=build(witness_actions=actions)['witness']
        metadata['search_report']=str(report_path)
        metadata['search_report_sha256']=hashlib.sha256(report_path.read_bytes()).hexdigest()
        swf.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        if args.build_only:return 0
        folder=ROOT/'measurements/extended_path'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        print(f'Replay {len(actions)} actions; ends on death or completion. Space to prepare, then Space to start.',flush=True)
        try:
            subprocess.run([sys.executable,str(ROOT/'launch_logged_autopilot.py'),
                            '--swf',str(swf),'--log-dir',str(folder)],check=True)
        except KeyboardInterrupt:
            print('Interrupted. Use --analyze LOG_FOLDER after the game has closed.')
            return 130
    result=analyze(folder,metadata)
    (folder/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    print('Summary:',folder/'summary.json')
    return 0 if result['survived_all_planned_updates'] else 1


if __name__=='__main__':raise SystemExit(main())
