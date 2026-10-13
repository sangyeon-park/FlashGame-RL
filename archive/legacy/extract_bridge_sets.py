"""Extract and independently check finite-time viable state/action sets.

Sets consist of retained floating-point STATES, not grid cells or neighborhoods.
This is a finite model certificate, NOT a robust continuous invariant set.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    meta=json.loads((a.folder/'result.json').read_text(encoding='utf-8'))
    # Candidate slots are checked again; padding/duplicate slots do not establish
    # new distinct physical states. Reject the graph if any reconstructed edge is unsafe.
    ids=np.arange(meta['width'],dtype=np.int32)
    reversed_edges=[]
    for path in sorted(a.folder.glob('parents_*.npz'),reverse=True):
        with np.load(path) as data:
            for parents,actions in zip(data['parents'][::-1],data['actions'][::-1]):
                pa=parents[ids].copy();ac=actions[ids].copy()
                previous=np.unique(pa)
                reversed_edges.append((previous,pa,ac,ids.copy()))
                ids=previous
    if ids.tolist()!=[0]:raise ValueError('Graph does not return to the unique recorded initial state')
    edges=reversed_edges[::-1]
    row=meta['injected_state']
    b=np.array([float(row['angle_before'])]);v=np.array([float(row['velocity_before'])]);o=np.array([float(row['outer_before'])])
    q=float(row['input_scale'])
    states=[];masks=[];successors=[];offsets=[0];qs=[];counts=[]
    margin=95.
    for previous,pa,ac,ids in edges:
        parent_pos=np.searchsorted(previous,pa)
        nv=v[parent_pos]+ac*q;nv+=o[parent_pos]*q/100
        nb=np.fmod(b[parent_pos]+nv,360.)
        nb=np.where(nb < -180,nb+360,np.where(nb > 180,nb-360,nb))
        margin=min(margin,float(np.min(nb+110)),float(np.min(80-nb)))
        if margin<0:raise ValueError('Reconstructed graph contains an unsafe transition; no certificate emitted')
        mask=np.zeros(len(b),dtype=np.uint8)
        dest=np.full((len(b),3),-1,dtype=np.int64)
        for child,(par,action) in enumerate(zip(parent_pos,ac)):
            mask[par]|=1<<int(action+1)
            dest[par,action+1]=offsets[-1]+len(b)+child
        if np.any(mask==0):raise ValueError('Dead node in backward-selected set')
        states.append(np.column_stack((b,v,o)));masks.append(mask);successors.append(dest)
        counts.append(len(b));qs.append(q);offsets.append(offsets[-1]+len(b))
        b,v,o=nb,nv,nb/3;q+=.002
    states.append(np.column_stack((b,v,o)));masks.append(np.zeros(len(b),dtype=np.uint8))
    successors.append(np.full((len(b),3),-1,dtype=np.int64));counts.append(len(b));offsets.append(offsets[-1]+len(b))
    if not 86<=(q-.002)%360<=274:raise ValueError('Terminal layer is outside the analytic safety band')
    np.savez_compressed(a.folder/'multi_step_sets.npz',states=np.concatenate(states),
        action_masks=np.concatenate(masks),successors=np.concatenate(successors),
        layer_offsets=np.array(offsets),q=np.array(qs))
    report=dict(kind='finite_time_discrete_state_controlled_sets',layers=len(counts),
        total_state_slots=sum(counts),minimum_layer_slots=min(counts),maximum_layer_slots=max(counts),
        layers_with_multiple_slots=sum(n>1 for n in counts),terminal_q=q-.002,
        transitions_independently_checked=True,minimum_transition_margin=margin,
        terminal_in_one_step_coverage_band=True,continuous_neighborhood_certified=False,
        global_invariance_proven=False,actual_engine_verified=False,
        note='Only listed states/allowed actions are certified in the floating model. Nearby states and future weak bands are not covered.')
    (a.folder/'multi_step_sets.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
