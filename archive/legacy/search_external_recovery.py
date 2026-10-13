"""Branch before an online-policy failure; finite approximate search, no game."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time
import numpy as np

from external_planner import advance
from online_stable_controller import slopes, wrap_array

ROOT=Path(__file__).resolve().parent


def search(initial,frame,target_q,width=4096,cell=1e-7,margin=.01):
    b=np.array([initial[0]]);v=np.array([initial[1]]);o=np.array([initial[2]]);q=initial[3]
    parents=[];choices=[];counts=[];pruned=False;began=time.perf_counter()
    reached=False
    while True:
        nv=v[:,None]+q*np.array([-1,0,1]);nv+=o[:,None]*q/100
        nb=wrap_array(b[:,None]+nv)
        indices=np.flatnonzero((nb>=-110+margin)&(nb<=80-margin))
        counts.append(int(len(indices)))
        if not len(indices):break
        bb=nb.ravel()[indices];vv=nv.ravel()[indices];phase=wrap_array(vv)
        h=slopes(q,1)[0]
        score=wrap_array(phase+h*bb)**2+1e-10*bb**2
        order=np.argsort(score,kind='stable')
        if cell:
            cells=np.column_stack((np.floor(bb[order]/cell),np.floor(phase[order]/cell)))
            _,unique=np.unique(cells,axis=0,return_index=True)
            chosen=order[np.sort(unique)[:width]]
        else:chosen=order[:width]
        pruned=pruned or len(chosen)<len(indices)
        ix=indices[chosen]
        parents.append((ix//3).astype(np.int32));choices.append((ix%3-1).astype(np.int8))
        b=bb[chosen];v=vv[chosen];o=b/3
        reached=q>=target_q;q+=.002
        if reached:break
    index=0;actions=[]
    for pa,ac in zip(reversed(parents),reversed(choices)):
        actions.append(int(ac[index]));index=int(pa[index])
    actions.reverse();state=tuple(initial);minimum=95.
    for action in actions:
        state=advance(state,action);minimum=min(minimum,state[0]+110,80-state[0])
    return dict(status='target_reached' if reached else 'search_candidates_exhausted_NOT_global_impossibility',
        start_frame=frame,initial_state=initial,target_q=target_q,actions=actions,
        last_safe_frame=frame+len(actions)-1,final_state_before_next_update=state,
        safe_updates=len(actions),minimum_margin=minimum,counts=counts,pruning_used=pruned,
        last_safe_q=state[3]-.002 if actions else None,
        width=width,cell=cell,margin=margin,compute_seconds=time.perf_counter()-began,
        scalar_replay_verified=True,actual_engine_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('--target-q',type=float,default=720.2)
    p.add_argument('--width',type=int,default=4096)
    p.add_argument('--cell',type=float,default=1e-7)
    p.add_argument('--backsteps',type=int,nargs='+',default=[16,64,256,1024,2048])
    args=p.parse_args()
    if args.width<1 or args.cell<0 or not math.isfinite(args.cell) or min(args.backsteps)<1 or not math.isfinite(args.target_q):p.error('invalid limits')
    report=json.loads(args.report.read_text(encoding='utf-8'));tail=report.get('recent_transitions',[])
    if not tail:p.error('Report needs recent_transitions; rerun the checkpoint-enabled benchmark')
    byframe={r['frame']:r for r in tail};stop=report['last_safe_frame']+1
    folder=ROOT/'measurements/external_recovery'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True);attempts=[]
    for back in args.backsteps:
        frame=stop-back
        if frame not in byframe:continue
        initial=byframe[frame]['state_before']
        if not initial[3]<args.target_q<initial[3]+10:p.error('Use a local target within 10 q units')
        result=search(initial,frame,args.target_q,args.width,args.cell)
        attempts.append({k:v for k,v in result.items() if k not in ('actions','counts')})
        (folder/f'branch_{frame}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(attempts[-1]),flush=True)
        if result['status']=='target_reached':break
    summary=dict(source_report=str(args.report.resolve()),attempts=attempts,
        qualification='Alternative model witness only; not yet an online policy or real-engine verification.')
    (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Result:',folder/'summary.json')


if __name__=='__main__':main()
