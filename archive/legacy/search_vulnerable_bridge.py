"""Bounded forward search to the next analytic safe-action band.

Retains exact floating states (never snaps to grid). Pruning is heuristic;
failure cannot prove nonexistence. Parent chunks keep RAM bounded.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from search_survival_path import normalize_rotation

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=178838)
    p.add_argument('--target-q',type=float,default=446.01)
    p.add_argument('--width',type=int,default=2048)
    p.add_argument('--cell',type=float,default=.01)
    p.add_argument('--margin',type=float,default=.01)
    p.add_argument('--rank',choices=('center','stable'),default='center')
    a=p.parse_args()
    if a.width<1 or a.cell<=0 or not 0<=a.margin<95:p.error('Invalid limits')
    source=ROOT/'measurements/runs/20260920_232532_182489/states.csv'
    with source.open(encoding='utf-8',newline='') as src:rows=list(csv.DictReader(src))
    row=next(r for r in rows if int(r['frame'])==a.start)
    q=float(row['input_scale'])
    if a.target_q<=q:p.error('Target must be later than start')
    out=ROOT/'measurements/vulnerable_bridge'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print('Output:',out,flush=True)
    b=np.array([float(row['angle_before'])]);v=np.array([float(row['velocity_before'])]);o=np.array([float(row['outer_before'])])
    chunk_size=500
    pa=np.zeros((chunk_size,a.width),dtype=np.int32)
    ac=np.zeros((chunk_size,a.width),dtype=np.int8)
    chunks=[];depth=0;fill=0;stop='pruned_candidates_extinct_NOT_impossibility'
    counts=[]
    while True:
        nv=v[:,None]+q*np.array([-1,0,1]);nv+=o[:,None]*q/100
        nb=np.fmod(b[:,None]+nv,360.)
        nb=np.where(nb < -180,nb+360,np.where(nb > 180,nb-360,nb))
        ix=np.flatnonzero((nb>=-110+a.margin)&(nb<=80-a.margin))
        if not len(ix):break
        bb=nb.ravel()[ix];vv=nv.ravel()[ix]
        phase=np.fmod(vv,360.)
        phase=np.where(phase < -180,phase+360,np.where(phase > 180,phase-360,phase))
        if a.rank=='stable':
            h=(q+.002*65)/300
            for ahead in range(64,0,-1):
                h=(q+.002*ahead)/300+h/(1+h)
            residual=np.fmod(phase+h*bb,360.)
            residual=np.where(residual < -180,residual+360,np.where(residual > 180,residual-360,residual))
            score=residual**2+1e-10*bb**2
        else:score=(bb+15)**2+.3*phase**2
        order=np.argsort(score,kind='stable')
        cells=np.column_stack((np.floor(bb[order]/a.cell),np.floor(phase[order]/a.cell)))
        _,unique=np.unique(cells,axis=0,return_index=True)
        chosen=order[np.sort(unique)[:a.width]]
        selected=ix[chosen]
        pa[fill,:len(chosen)]=selected//3;ac[fill,:len(chosen)]=selected%3-1
        b=bb[chosen];v=vv[chosen];o=b/3
        depth+=1;fill+=1
        if depth%500==0:
            info=dict(frame=a.start+depth-1,q=q,candidates=len(b))
            counts.append(info);print(info,flush=True)
        reached=q>=a.target_q
        if fill==chunk_size or reached:
            path=out/f'parents_{len(chunks):04d}.npz'
            np.savez(path,parents=pa[:fill],actions=ac[:fill])
            chunks.append(path);fill=0
        if reached:
            stop='target_q_reached';break
        q+=.002
    if fill:
        path=out/f'parents_{len(chunks):04d}.npz'
        np.savez(path,parents=pa[:fill],actions=ac[:fill]);chunks.append(path)
    index=int(np.argmax(np.minimum(b+110,80-b)))
    actions=[]
    for path in reversed(chunks):
        with np.load(path) as data:
            for parents,choices in zip(data['parents'][::-1],data['actions'][::-1]):
                actions.append(int(choices[index]));index=int(parents[index])
    actions.reverse()
    rb,rv,ro,rq=[float(row[k]) for k in ('angle_before','velocity_before','outer_before','input_scale')]
    states=[];margin=95.
    for i,action in enumerate(actions):
        before=(rb,rv,ro)
        rv+=action*rq;rv+=ro*rq/100;rb=normalize_rotation(rb+rv);ro=rb/3
        margin=min(margin,rb+110,80-rb)
        if margin<0:raise AssertionError('Scalar replay diverged from vector search')
        states.append((a.start+i,rq,action,*before,rb,rv))
        rq+=.002
    with (out/'witness.csv').open('w',newline='',encoding='utf-8') as dst:
        writer=csv.writer(dst);writer.writerow(['frame','q','action','angle_before','velocity_before','outer_before','angle_after','velocity_after']);writer.writerows(states)
    np.save(out/'actions.npy',np.array(actions,dtype=np.int8))
    result=dict(status=stop,start_frame=a.start,last_safe_frame=a.start+len(actions)-1,
        source_log=str(source),injected_state=row,target_q=a.target_q,last_safe_q=rq-.002,
        width=a.width,cell=a.cell,rank=a.rank,minimum_margin=margin,scalar_replay_verified=True,
        actual_engine_verified=False,global_invariance_proven=False,
        endpoint_in_one_step_coverage_band=86<=(rq-.002)%360<=274,
        qualification='Single model witness from recorded state; not a controlled set certificate or from-start engine record',counts=counts)
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('counts','injected_state')},indent=2),flush=True)


if __name__=='__main__':main()
