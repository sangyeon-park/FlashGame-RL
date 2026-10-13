"""Receding-horizon feedback using the stable-curve residual; no stored actions."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
from search_survival_path import normalize_rotation


def slopes(q,horizon):
    h=(q+.002*(horizon+64))/300
    result=np.empty(horizon)
    for ahead in range(horizon+63,0,-1):
        h=(q+.002*ahead)/300+h/(1+h)
        if ahead<=horizon:result[ahead-1]=h
    return result


def wrap_array(x):
    x=np.fmod(x,360.)
    return np.where(x < -180,x+360,np.where(x > 180,x-360,x))


class StableController:
    def __init__(self,horizon=24,width=64,margin=.01,retain_plan=False,cell=0.):
        self.horizon=horizon;self.width=width;self.margin=margin
        self.retain_plan=retain_plan;self.pending=[]
        self.cell=cell

    def act(self,angle,velocity,outer,q):
        angle,velocity,outer,q=map(float,(angle,velocity,outer,q))
        root_q=q
        h=slopes(q,self.horizon)
        b=np.array([angle]);v=np.array([velocity]);o=np.array([outer]);first=np.array([0])
        candidate_v=velocity+q*np.array([-1,0,1]);candidate_v+=outer*q/100
        next_b=wrap_array(angle+candidate_v)
        best=int(np.argmax(np.minimum(next_b+110,80-next_b)))-1
        parents=[];choices=[]
        for depth in range(self.horizon):
            nv=v[:,None]+q*np.array([-1,0,1]);nv+=o[:,None]*q/100
            nb=wrap_array(b[:,None]+nv)
            indices=np.flatnonzero((nb>=-110+self.margin)&(nb<=80-self.margin))
            if not len(indices):break
            bb=nb.ravel()[indices];vv=nv.ravel()[indices]
            residual=wrap_array(wrap_array(vv)+h[depth]*bb)
            score=residual**2+1e-10*bb**2
            order=np.argsort(score,kind='stable')
            if self.cell:
                cells=np.column_stack((np.floor(bb[order]/self.cell),np.floor(wrap_array(vv[order])/self.cell)))
                _,unique=np.unique(cells,axis=0,return_index=True)
                chosen=order[np.sort(unique)[:self.width]]
            else:chosen=order[:self.width]
            parents.append((indices//3)[chosen]);choices.append((indices%3-1)[chosen])
            first=(indices%3-1 if depth==0 else first[indices//3])[chosen]
            b=bb[chosen];v=vv[chosen];o=b/3
            best=int(first[0]);q+=.002
        if self.retain_plan:
            plan=[];index=0
            for pa,ac in zip(reversed(parents),reversed(choices)):
                plan.append(int(ac[index]));index=int(pa[index])
            plan.reverse()
            # Revalidate the previously selected suffix against the real state.
            pb,pv,po,pq=angle,velocity,outer,root_q
            old=[]
            for action in self.pending:
                pv+=action*pq;pv+=po*pq/100;pb=normalize_rotation(pb+pv);po=pb/3
                if not -110+self.margin<=pb<=80-self.margin:break
                old.append(action);pq+=.002
            if len(old)>len(plan):plan=old
            if plan:best=plan[0];self.pending=plan[1:]
            else:self.pending=[]
        return best


def benchmark(horizon,width,steps,perturbations,retain_plan=False,cell=0.,start=178838):
    source=Path('measurements/runs/20260920_232532_182489/states.csv')
    with source.open(encoding='utf-8',newline='') as src:
        initial=next(r for r in csv.DictReader(src) if int(r['frame'])==start)
    cases=[('recorded',0.,0.)]
    if perturbations:cases += [('b_plus',.001,0.),('b_minus',-.001,0.),('v_plus',0.,.001),('v_minus',0.,-.001)]
    results=[]
    for name,db,dv in cases:
        b=float(initial['angle_before'])+db;v=float(initial['velocity_before'])+dv
        o=float(initial['outer_before']) if db==0 else b/3
        q=float(initial['input_scale']);ctrl=StableController(horizon,width,retain_plan=retain_plan,cell=cell)
        safe=0;minimum_margin=95.;began=time.perf_counter()
        for i in range(steps):
            action=ctrl.act(b,v,o,q)
            v+=action*q;v+=o*q/100;b=normalize_rotation(b+v);o=b/3
            margin=min(b+110,80-b)
            minimum_margin=min(minimum_margin,margin)
            if margin<0:break
            safe+=1;q+=.002
        result=dict(case=name,delta_b=db,delta_v=dv,safe_updates=safe,
                    reached_budget=safe==steps,last_tested_q=q,minimum_margin=minimum_margin,
                    compute_seconds=time.perf_counter()-began)
        results.append(result);print(result,flush=True)
    report=dict(horizon=horizon,width=width,steps=steps,retain_plan=retain_plan,cell=cell,start_frame=start,results=results,
                actual_engine_verified=False,robust_region_certified=False)
    folder=Path('measurements/online_stable');folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'h{horizon}_w{width}_steps{steps}_perturb{int(perturbations)}_retain{int(retain_plan)}_cell{cell}_start{start}.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8');print('Report:',path)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--horizon',type=int,default=24);p.add_argument('--width',type=int,default=64)
    p.add_argument('--steps',type=int,default=1163);p.add_argument('--perturbations',action='store_true')
    p.add_argument('--retain-plan',action='store_true')
    p.add_argument('--cell',type=float,default=0.)
    p.add_argument('--start',type=int,default=178838)
    a=p.parse_args()
    if min(a.horizon,a.width,a.steps)<1:p.error('Limits must be positive')
    benchmark(a.horizon,a.width,a.steps,a.perturbations,a.retain_plan,a.cell,a.start)
