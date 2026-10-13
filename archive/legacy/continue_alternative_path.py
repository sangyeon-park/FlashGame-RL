"""User-run continuation until death; injected-state diagnostic, not a record."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import subprocess
import sys

from verify_alternative_path import ROOT, START, build


def summarize(folder, metadata):
    with (folder/'states.csv').open(encoding='utf-8', newline='') as source:
        rows=list(csv.DictReader(source))
    prefix_ok=len(rows)>=10
    for i,(r,p) in enumerate(zip(rows,metadata['expected'])):
        prefix_ok=prefix_ok and int(r['frame'])==p['frame'] and r['going']=='yes' and int(r['action'])==metadata['actions'][i]
        if r['going']=='yes':
            prefix_ok=prefix_ok and abs(float(r['angle_after'])-p['angle'])<.01 and abs(float(r['velocity_after'])-p['velocity'])<.01
    contiguous=bool(rows) and all(int(r['frame'])==START+i and r['episode']==rows[0]['episode'] for i,r in enumerate(rows))
    safe=[r for r in rows if r['going']=='yes' and -110<=float(r['angle_after'])<=80]
    last=rows[-1] if rows else None
    handoff=rows[9] if len(rows)>=10 else None
    last_safe=safe[-1] if safe else None
    result=dict(run_kind='injected_state_continuation_NOT_distance_record',
        prefix_verified=bool(prefix_ok),continuous_log=contiguous,
        status='fell' if last and last['going']=='no' else 'interrupted_or_incomplete',
        final_frame=int(last['frame']) if last else None,
        final_logged_distance_m=int(last['distance_m']) if last else None,
        last_safe_distance_m=int(last_safe['distance_m']) if last_safe else None,
        reference='Extra safe survival measured after the 10-action handoff at frame 178847, not from title-screen time.')
    if prefix_ok and last_safe:
        extra=int(last_safe['frame'])-int(handoff['frame'])
        result.update(extra_safe_frames=extra,
            extra_safe_distance_m=int(last_safe['distance_m'])-int(handoff['distance_m']),
            extra_safe_wall_seconds=(int(last_safe['wall_ms'])-int(handoff['wall_ms']))/1000,
            nominal_extra_safe_seconds_at_30fps=extra/30)
    if not prefix_ok or not contiguous:result['status']='invalid_or_prefix_not_reproduced'
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--build-only',action='store_true')
    args=parser.parse_args()
    swf,metadata=build(continue_feedback=True)['continuation']
    if args.build_only:return 0
    folder=ROOT/'measurements/alternative_continuation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    print('Replay 10 verified actions, then feedback until death. Close the game to stop early.',flush=True)
    try:
        subprocess.run([sys.executable,str(ROOT/'launch_logged_autopilot.py'),
                        '--swf',str(swf),'--log-dir',str(folder)],check=True)
    except KeyboardInterrupt:
        print('Stopped by user; measurements may be incomplete.')
    result=summarize(folder,metadata)
    result['ruffle_sha256']=hashlib.sha256((ROOT/'emulator/ruffle.exe').read_bytes()).hexdigest()
    (folder/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    print('Result:',folder/'summary.json')
    return 0 if result['prefix_verified'] and result['continuous_log'] else 1


if __name__=='__main__':raise SystemExit(main())
