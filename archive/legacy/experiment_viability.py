"""Approximate backward survival sets; results require continuous-model replay.

Interpolation and frozen difficulty mean failure is NOT an impossibility proof.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from survival_model import StorkState, step
from survival_policy import OneStepMpcPolicy


class ViabilityPolicy:
    def __init__(self, spacing=1., horizon=80):
        self.spacing = spacing
        self.horizon = horizon
        self.angles = np.linspace(-110, 80, round(190/spacing)+1)
        self.velocities = np.linspace(-190, 190, round(380/spacing)+1)
        self.b, self.v = np.meshgrid(self.angles, self.velocities, indexing='ij')
        self.cache = {}

    def indices(self, b, v):
        x = (b+110)/self.spacing
        y = (v+190)/self.spacing
        inside = (x>=0)&(x<=len(self.angles)-1)&(y>=0)&(y<=len(self.velocities)-1)
        x = np.clip(x,0,len(self.angles)-1.00000001)
        y = np.clip(y,0,len(self.velocities)-1.00000001)
        i,j = x.astype(int), y.astype(int)
        return i,j,x-i,y-j,inside

    @staticmethod
    def interpolate(values, mapping):
        i,j,x,y,inside = mapping
        return inside*((1-x)*(1-y)*values[i,j]+x*(1-y)*values[i+1,j]
                      +(1-x)*y*values[i,j+1]+x*y*values[i+1,j+1])

    def table(self, scale):
        key = round(scale)
        if key not in self.cache:
            maps=[]
            for a in (-1,0,1):
                v=self.v+key*(a+self.b/300)
                maps.append(self.indices(self.b+v,v))
            values=np.ones_like(self.b)
            for _ in range(self.horizon):
                values=np.maximum.reduce([self.interpolate(values,m) for m in maps])
            self.cache[key]=values
        return self.cache[key]

    def act(self, s):
        scale=s.input_scale+.002
        table=self.table(scale)
        scores=[]
        for a in (-1,0,1):
            nxt=step(s,a)
            value=float(self.interpolate(table,self.indices(np.asarray(nxt.body_rotation),np.asarray(nxt.angular_velocity))))
            margin=min(nxt.body_rotation+110,80-nxt.body_rotation)
            scores.append((value,margin,-abs(nxt.angular_velocity),a))
        return max(scores)[3]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--spacing',type=float,default=1.)
    p.add_argument('--horizon',type=int,default=80)
    p.add_argument('--target',type=int,default=130000)
    args=p.parse_args()
    policy=ViabilityPolicy(args.spacing,args.horizon)
    baseline=OneStepMpcPolicy()
    s=StorkState();xx=xs=0.;actions=[];minimum_margin=95.
    while s.alive:
        action=baseline.act(s) if s.input_scale<120 else policy.act(s)
        xx+=xs;xs=s.input_scale*3
        s=step(s,action);actions.append(action)
        minimum_margin=min(minimum_margin,s.body_rotation+110,80-s.body_rotation)
        if s.frame%10000==0:
            print('progress',s.frame,int(xx*3/550),s.body_rotation,flush=True)
        if int(xx*3/550)>=args.target:break
    # Recompute every transition with the public scalar model from initial state.
    replay=StorkState()
    for a in actions: replay=step(replay,a)
    assert replay==s
    result=dict(method='backward interpolated finite-horizon viability',
        spacing=args.spacing,horizon=args.horizon,frames=s.frame,distance_m=int(xx*3/550),
        alive=s.alive,minimum_margin=minimum_margin,replay_verified=True,
        note='approximate grid and frozen scale, no impossibility proof')
    out=Path('measurements/viability');out.mkdir(parents=True,exist_ok=True)
    name=f'grid{args.spacing}_h{args.horizon}'
    (out/(name+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.save(out/(name+'_actions.npy'),np.asarray(actions,dtype=np.int8))
    print(result,flush=True)


if __name__=='__main__':main()
