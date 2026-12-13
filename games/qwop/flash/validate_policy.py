"""Check identical greedy decisions through the actual 253-feature policy ABI."""
from contextlib import closing
from pathlib import Path
import argparse
import hashlib
import io
import json
import numpy as np
import torch
from envs.qwop.flash.state import encode
from models.registry import build_model
from .runtime import FlashRunner
from .fast_runtime import DirectRunner


@torch.no_grad()
def validate(checkpoint,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    payload=Path(checkpoint).read_bytes();(output/'reference.pt').write_bytes(payload)
    saved=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=False)
    model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict'],strict=True);model.eval();torch.set_num_threads(1)
    features=saved['env_config']['qwop_observation_features'];rows=[[],[],[],[]];actions=[];same_actions=True
    encoding=saved['env_config'].get('policy_encoding','raw_v0')
    with closing(FlashRunner(1,autoreset=False,log_dir=output/'native')) as a,closing(DirectRunner(1,autoreset=False)) as b:
        x,y=a.initial,b.initial
        for frame in range(7500):
            aa=int(model(encode(torch.from_numpy(x),features,encoding)).argmax(-1));bb=int(model(encode(torch.from_numpy(y),features,encoding)).argmax(-1));same_actions&=aa==bb
            if aa!=bb:raise AssertionError(('Policy action mismatch',frame,aa,bb))
            actions.append(aa);u,v=a.step([aa]),b.step([bb]);x,y=u[0],v[0]
            for dest,value in zip(rows,[x[0],y[0],u[2][0],v[2][0]]):dest.append(value.copy())
            if u[2][0,1] or v[2][0,1]:break
    native,direct,ns,ds=map(np.asarray,rows)
    np.savez_compressed(output/'policy.npz',native=native,direct=direct,native_stats=ns,direct_stats=ds,actions=actions)
    report=dict(frames=len(actions),same_actions=same_actions,max_abs=float(np.abs(native-direct).max()),
        observation_close=bool(np.allclose(native,direct,rtol=1e-5,atol=2e-6)),states_exact=np.array_equal(native[:,244:],direct[:,244:]),
        end_frames_exact=np.array_equal(ns[:,[1,2,6,7]],ds[:,[1,2,6,7]]),
        reward_max_abs=float(np.abs(ns[:,0]-ds[:,0]).max()),checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
        checkpoint_global_step=saved['global_step'],policy_encoding=encoding,provenance='original start, learned greedy policy, actual 253-dimensional projection')
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);a=p.parse_args();validate(a.checkpoint,a.output)
