"""Bounded exhaustive retrospective search. A resource cap is NOT extinction."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from search_survival_path import normalize_rotation


def search(row, start, steps, cap, beam_width=0):
    b=np.array([float(row['angle_before'])]);v=np.array([float(row['velocity_before'])])
    o=np.array([float(row['outer_before'])]);q=float(row['input_scale'])
    parents=[];choices=[];counts=[]
    status='horizon_reached'
    pruned=False
    for depth in range(steps):
        nv=v[:,None]+q*np.array([-1,0,1])
        nv=nv+o[:,None]*q/100
        nb=np.fmod(b[:,None]+nv,360.)
        nb=np.where(nb < -180,nb+360,np.where(nb > 180,nb-360,nb))
        ix=np.flatnonzero((nb>=-110)&(nb<=80))
        counts.append(dict(frame=start+depth,survivors=len(ix)))
        if not len(ix):
            status='pruned_candidates_extinct_NOT_impossibility' if pruned else 'all_branches_extinct_in_model'
            break
        if len(ix)>cap and not beam_width:
            status='resource_cap_NOT_extinction'
            break
        if beam_width and (pruned or len(ix)>cap):
            pruned=True
            bb=nb.ravel()[ix];vv=np.fmod(nv.ravel()[ix],360.)
            vv=np.where(vv < -180,vv+360,np.where(vv > 180,vv-360,vv))
            order=np.argsort((bb+15)**2+.3*vv**2,kind='stable')
            cells=np.column_stack((np.floor(bb[order]*10),np.floor(vv[order]*10)))
            _,unique=np.unique(cells,axis=0,return_index=True)
            ix=ix[order[np.sort(unique)[:beam_width]]]
        parents.append((ix//3).astype(np.int32));choices.append((ix%3-1).astype(np.int8))
        b=nb.ravel()[ix];v=nv.ravel()[ix];o=b/3;q+=.002
    # A witness to the last fully retained layer; no claim of indefinite survival.
    index=int(np.argmax(np.minimum(b+110,80-b)))
    actions=[]
    for pa,ac in zip(reversed(parents),reversed(choices)):
        actions.append(int(ac[index]));index=int(pa[index])
    actions.reverse()
    rb,rv,ro,rq=[float(row[k]) for k in ('angle_before','velocity_before','outer_before','input_scale')]
    for a in actions:
        rv+=a*rq;rv+=ro*rq/100;rb=normalize_rotation(rb+rv);ro=rb/3;rq+=.002
        assert -110<=rb<=80
    return dict(start_frame=start,status=status,counts=counts,pruning_used=pruned,
                last_witness_frame=start+len(actions)-1,actions=actions,
                witness_scalar_replay_verified=True,final_angle=rb,final_velocity=rv)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--log',type=Path,default=Path('measurements/runs/20260920_232532_182489/states.csv'))
    p.add_argument('--start',type=int,default=178838)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--cap',type=int,default=200000)
    p.add_argument('--backstep',type=int,default=5)
    p.add_argument('--attempts',type=int,default=13)
    p.add_argument('--beam-width',type=int,default=0,help='Optional approximate continuation after cap; 0 preserves exhaustive-only behavior')
    a=p.parse_args()
    if min(a.steps,a.cap,a.backstep,a.attempts)<1:p.error('Limits must be positive')
    with a.log.open(encoding='utf-8',newline='') as src:rows=list(csv.DictReader(src))
    byframe={int(r['frame']):r for r in rows}
    if len(byframe)!=len(rows):p.error('Provide a single-episode log')
    results=[]
    for attempt in range(a.attempts):
        start=a.start-a.backstep*attempt
        r=search(byframe[start],start,a.steps+a.start-start,a.cap,a.beam_width)
        results.append(r)
        print(json.dumps({k:v for k,v in r.items() if k not in ('actions','counts')}),flush=True)
        print('tail counts',r['counts'][-12:],flush=True)
        if r['status']!='all_branches_extinct_in_model':break
    out=Path('measurements/branch_extension');out.mkdir(parents=True,exist_ok=True)
    name=f'start{a.start}_steps{a.steps}_cap{a.cap}_back{a.backstep}_attempts{a.attempts}_beam{a.beam_width}.json'
    report=dict(source_log=str(a.log),source_sha256=hashlib.sha256(a.log.read_bytes()).hexdigest(),
                limits=vars(a)|{'log':str(a.log)},results=results,
                qualification='No pruning/merging before cap; float model from rounded trace state, not real-engine proof.')
    (out/name).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Report:',out/name)


if __name__=='__main__':main()
