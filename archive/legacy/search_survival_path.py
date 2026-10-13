"""Search for a model witness trajectory; pruning cannot prove impossibility."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from survival_model import StorkState, step
from survival_policy import OneStepMpcPolicy


def normalize_rotation(angle):
    angle=math.fmod(angle,360.)
    return angle+360 if angle < -180 else angle-360 if angle > 180 else angle


def swf_order_step(s,a,wrap_rotation=False):
    q=s.input_scale+.002
    v=s.angular_velocity+a*q
    alive=-110<=s.body_rotation<=80
    if alive:
        outer=s.body_rotation/3
        v+=outer*q/100
        b=s.body_rotation+v
        if wrap_rotation:b=normalize_rotation(b)
    else:b=s.body_rotation;v=0.
    return StorkState(s.frame+1,b,v,q,alive)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--width',type=int,default=512)
    parser.add_argument('--target',type=int,default=130000)
    parser.add_argument('--margin',type=float,default=0.)
    parser.add_argument('--arithmetic',choices=('model','swf'),default='swf')
    parser.add_argument('--prefix-frames',type=int,default=60000)
    parser.add_argument('--cell-size',type=float,default=2.)
    parser.add_argument('--wrap-rotation',action='store_true')
    args=parser.parse_args()
    if args.width<1 or args.target<1 or args.prefix_frames<0 or args.cell_size<=0 or not 0<=args.margin<95:
        parser.error('Invalid search limits')
    if args.wrap_rotation and args.arithmetic!='swf':
        parser.error('--wrap-rotation requires --arithmetic swf')
    transition=step if args.arithmetic=='model' else lambda s,a:swf_order_step(s,a,args.wrap_rotation)
    s=StorkState();base=OneStepMpcPolicy();prefix=[];xx=xs=0.
    while s.frame<args.prefix_frames and int(xx/550*3)<args.target:
        a=base.act(s);prefix.append(a);xx+=xs;xs=s.input_scale*3;s=transition(s,a)
        assert s.alive
    b=np.array([s.body_rotation]);v=np.array([s.angular_velocity]);q=s.input_scale
    ancestry=[];choices=[];frame=s.frame
    exhausted=False
    while int(xx/550*3)<args.target:
        xx+=xs;xs=q*3;q+=.002;frame+=1
        nv=v[:,None]+q*np.array([-1,0,1])[None,:]
        gravity=b[:,None]*q/300 if args.arithmetic=='model' else (b[:,None]/3)*q/100
        nv=nv+gravity
        nb=b[:,None]+nv
        if args.wrap_rotation:
            nb=np.fmod(nb,360.)
            nb=np.where(nb < -180,nb+360,np.where(nb > 180,nb-360,nb))
        flat=np.flatnonzero((nb>=-110+args.margin)&(nb<=80-args.margin))
        if not len(flat):
            exhausted=True
            break
        bb=nb.ravel()[flat];vv=nv.ravel()[flat]
        order=np.argsort((bb+15)**2+.3*vv**2,kind='stable')
        # Keep distinct phase-space cells, but never snap an actual state.
        cells=np.column_stack((np.floor((bb[order]+110)/args.cell_size),
                               np.floor(vv[order]/args.cell_size)))
        _,indices=np.unique(cells,axis=0,return_index=True)
        selected=order[np.sort(indices)[:args.width]]
        selected_flat=flat[selected]
        ancestry.append((selected_flat//3).astype(np.int32))
        choices.append((selected_flat%3-1).astype(np.int8))
        b=bb[selected];v=vv[selected]
        if frame%5000==0:print('search',frame,int(xx*3/550),'survivors',len(b),flush=True)
    success=int(xx/550*3)>=args.target and not exhausted
    suffix=[];index=0
    for parents,actions in zip(reversed(ancestry),reversed(choices)):
        suffix.append(int(actions[index]));index=int(parents[index])
    actions=prefix+suffix[::-1]
    replay=StorkState();rx=rs=0.;margin=95.
    for a in actions:
        rx+=rs;rs=replay.input_scale*3;replay=transition(replay,a)
        margin=min(margin,replay.body_rotation+110,80-replay.body_rotation)
        assert replay.alive and margin>=0, 'Witness failed exact scalar replay'
    result=dict(target=args.target,reached=success,frames=replay.frame,
        distance_m=int(rx/550*3),minimum_margin=margin,width=args.width,required_margin=args.margin,
        prefix_frames=args.prefix_frames,cell_size=args.cell_size,
        stop_reason='target_reached' if success else 'pruned_beam_exhausted_not_impossibility',
        replay_verified=True,arithmetic=args.arithmetic,
        wrap_rotation=args.wrap_rotation,
        note='single model witness, not a robust runtime policy')
    out=Path('measurements/viability');out.mkdir(parents=True,exist_ok=True)
    name=f'path_width{args.width}_target{args.target}_margin{args.margin}_{args.arithmetic}_prefix{args.prefix_frames}_cell{args.cell_size}'
    if args.wrap_rotation:name+='_wrap'
    np.save(out/(name+'_actions.npy'),np.asarray(actions,dtype=np.int8))
    (out/(name+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result,flush=True)


if __name__=='__main__':main()
