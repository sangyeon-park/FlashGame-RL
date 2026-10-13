"""Exhaustive short-horizon model audit of a planner stop. Never launches a game."""
import argparse
import json
from pathlib import Path
from extend_survival_branches import search


def audit(report, steps=32, cap=200000):
    state=report['final_state_before_next_update']
    row=dict(zip(('angle_before','velocity_before','outer_before','input_scale'),state))
    result=search(row,report['last_safe_frame']+1,steps,cap)
    result.update(initial_state=state,steps_limit=steps,cap=cap,
        qualification='Only this exact floating-point model state. Does not exclude earlier alternative paths or prove real-engine/global impossibility.')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--cap',type=int,default=200000)
    args=p.parse_args()
    if min(args.steps,args.cap)<1:p.error('positive limits required')
    result=audit(json.loads(args.report.read_text(encoding='utf-8')),args.steps,args.cap)
    path=args.report.with_name('stop_branch_audit.json')
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Report:',path)


if __name__=='__main__':main()
