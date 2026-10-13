"""User-run short online test near q=720. Model checkpoint, NOT a distance record."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
BRANCH=ROOT/'measurements/external_recovery/20260921_233912_822113/branch_359478.json'
SOURCE=ROOT/'measurements/external_planner/20260921_194619_915602'


def checkpoint():
    branch=json.loads(BRANCH.read_text(encoding='utf-8'))
    seed=json.loads((SOURCE/'planner_stats.json').read_text(encoding='utf-8'))[-1]
    with (SOURCE/'states.csv').open(encoding='utf-8',newline='') as src:
        row=next(r for r in csv.DictReader(src) if int(r['frame'])==seed['frame'])
    xx=float(row['distance_pixels']);q=seed['request_state'][3];xs=(q-.002)*3
    frame=seed['frame']+1;q+=.002
    while frame<branch['start_frame']:
        xx+=xs;xs=(q-.002)*3;q+=.002;frame+=1
    if q!=branch['initial_state'][3]:raise AssertionError('checkpoint q mismatch')
    return dict(frame=frame,state_before=branch['initial_state'],distance_pixels_before=xx,xs_before=xs,
        source_branch=str(BRANCH),source_engine_run=str(SOURCE),
        qualification='Model-derived state after verified engine prefix; injected once, online planning thereafter. Display distance reconstructed, not a from-start record.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-only',action='store_true')
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--control',action='store_true',help='Old width64/no-dedup policy; expected to stop')
    args=p.parse_args()
    if args.steps<1:p.error('steps must be positive')
    folder=ROOT/'measurements/q720_checkpoint'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True);path=folder/'checkpoint.json'
    path.write_text(json.dumps(checkpoint(),indent=2),encoding='utf-8')
    command=[sys.executable,str(ROOT/'verify_external_planner.py'),'--checkpoint',str(path),'--steps',str(args.steps)]
    if not args.control:command+=['--adaptive-recovery']
    if args.build_only:command+=['--build-only']
    print('Local q720 diagnostic: injected model state, online decisions; NOT a distance record.',flush=True)
    subprocess.run(command,check=True)


if __name__=='__main__':main()
