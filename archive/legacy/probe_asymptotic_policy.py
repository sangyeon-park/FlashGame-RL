"""Probe simple stable-graph feedback; finite survival is never an infinity proof."""
import argparse
import json
import math
from pathlib import Path

from external_planner import advance
from online_stable_controller import slopes
from search_survival_path import normalize_rotation


def choose(state,horizon):
    candidates=[]
    for action in (-1,0,1):
        try:nxt=advance(state,action)
        except ValueError:continue
        b,v,_,q=nxt
        h=slopes(q,horizon)[0]
        residual=normalize_rotation(v+h*b)
        candidates.append((residual*residual+1e-10*b*b,action,nxt,residual))
    if not candidates:return None
    return min(candidates,key=lambda item:item[0])


def run(frames,horizon):
    state=(0.,1.,0.,1.002);minimum=95.;max_residual=0.;counts=[0,0,0]
    stopped=None
    for frame in range(1,frames+1):
        selected=choose(state,horizon)
        if selected is None:
            stopped=frame;break
        _,action,state,residual=selected;counts[action+1]+=1
        minimum=min(minimum,state[0]+110,80-state[0])
        max_residual=max(max_residual,abs(residual))
    return dict(policy='one-step safe candidate minimizing stable-graph residual',
        requested_frames=frames,safe_updates=(stopped-1 if stopped else frames),
        stopped_frame=stopped,final_state=state,minimum_margin=minimum,
        maximum_wrapped_graph_residual=max_residual,action_counts=counts,
        slope_horizon=horizon,infinite_survival_proven=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--frames',type=int,default=2_000_000)
    p.add_argument('--slope-horizon',type=int,default=64);a=p.parse_args()
    if a.frames<1 or a.slope_horizon<1:p.error('positive limits required')
    result=run(a.frames,a.slope_horizon)
    out=Path('measurements/infinite_survival/asymptotic_policy_probe.json')
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Result:',out)


if __name__=='__main__':main()
