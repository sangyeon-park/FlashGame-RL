"""Finite bit-exact transition gate against original scalar and batched APIs."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,torch
from games.qwop_lyihub.runtime import reference_module,provenance,VENDOR
from envs.qwop_lyihub.config import LYiHubConfig
from envs.qwop_lyihub.env import LYiHubBatch
from envs.qwop_lyihub.state import encode,ENCODINGS

def exact(a,b):
    x=np.asarray(a,dtype=np.float32);y=np.asarray(b,dtype=np.float32)
    np.testing.assert_array_equal(x.view('u4'),y.view('u4'))

def validate(output,policy_encoding='raw_v0'):
    torch.set_num_threads(1);api=reference_module();identity=provenance();started=time.perf_counter()
    for n,h in identity['upstream_files'].items():
        assert hashlib.sha256((VENDOR/n).read_bytes()).hexdigest()==h,n
    cases={n:[a]*400 for n,a in [('none',0),('Q',1),('W',2),('O',4),('P',8),('QO',5),('WP',10)]}
    cases['alternating']=[5 if t//10%2==0 else 10 for t in range(400)]
    cases['random123']=np.random.default_rng(123).integers(0,16,400).tolist()
    cases['all16']=(list(range(16))*25)
    rows=[];total=0;timeouts=[]
    for mode in ['classic_100m','hurdle_110m','long_jump_30m']:
        cfg=LYiHubConfig(game_mode=mode,reward_profile=mode,policy_encoding=policy_encoding)
        for name,actions in cases.items():
            ref=api.RunningGameEnv(mode,mode);new=LYiHubBatch(cfg,1,'cpu',autoreset=False)
            try:
                obs,_=ref.reset();exact(new.reset().numpy()[0],encode(obs,cfg));running=0.
                for frame,a in enumerate(actions,1):
                    obs,reward,term,trunc,info=ref.step(a);actual=new.step([a]);running+=reward
                    exact(actual.obs.numpy()[0],encode(obs,cfg));exact(actual.final_obs.numpy()[0],encode(obs,cfg))
                    exact(actual.rewards.numpy()[0],reward)
                    exact(actual.episode_returns.numpy()[0],running)
                    for field,key in [('episode_distance','distance'),('episode_score','score'),('episode_time','time')]:exact(getattr(actual,field).numpy()[0],info[key])
                    assert bool(actual.terminated[0])==term and bool(actual.truncated[0])==trunc
                    assert bool(actual.episode_success[0])==info['success'] and int(actual.episode_frames[0])==frame
                    total+=1
                    if term or trunc:break
                rows.append(dict(mode=mode,case=name,frames=frame,terminated=term,truncated=trunc,bit_exact=True))
                exact(new.reset().numpy()[0],encode(ref.reset()[0],cfg))
            finally:new.close();del ref
        # Exact native timeout semantics, without shortening or injecting game state.
        for action in [0,2,8,10]:
            ref=api.RunningGameEnv(mode,mode);new=LYiHubBatch(cfg,1,'cpu',autoreset=False)
            try:
                obs,_=ref.reset();new.reset()
                for frame in range(1,cfg.max_episode_steps+2):
                    obs,r,t,tr,info=ref.step(action);a=new.step([action]);exact(a.final_obs.numpy()[0],encode(obs,cfg));exact(a.rewards.numpy()[0],r)
                    assert bool(a.terminated[0])==t and bool(a.truncated[0])==tr
                    total+=1
                    if t or tr:break
                if tr:timeouts.append(dict(mode=mode,action=action,frame=frame,time=info['time'],terminated=t,truncated=tr))
            finally:new.close();del ref
            if tr:break
    # Native batched same-step autoreset, worker isolation, and wrapper scalar outputs.
    vec=api.VectorRunningGameEnv(8,4,'classic_100m','classic_100m')
    classic=LYiHubConfig(policy_encoding=policy_encoding)
    new=LYiHubBatch(classic,8,'cpu')
    try:
        obs,_=vec.reset();exact(new.reset().numpy(),encode(obs,classic))
        rng=np.random.default_rng(8675309);ends=0
        for _ in range(500):
            actions=rng.integers(0,16,8);expected=vec.step_arrays(actions);actual=new.step(actions)
            exact(actual.obs.numpy(),encode(expected['obs'],classic));exact(actual.rewards.numpy(),expected['reward'])
            np.testing.assert_array_equal(actual.terminated.numpy(),expected['terminated'])
            np.testing.assert_array_equal(actual.truncated.numpy(),expected['truncated'])
            for i in np.flatnonzero(expected['has_final']):
                ends+=1;exact(actual.episode_score[i].numpy(),expected['final_score'][i]);exact(actual.episode_distance[i].numpy(),expected['final_distance'][i])
                exact(actual.episode_time[i].numpy(),expected['final_time'][i]);assert bool(actual.episode_success[i])==bool(expected['final_success'][i])
            total+=8
        assert ends>0
    finally:new.close();del vec
    new=LYiHubBatch(classic,2,'cpu')
    try:
        initial=new.reset()
        for _ in range(50):
            r=new.step([4,15],active_mask=[True,False]);assert torch.equal(r.obs[1],initial[1]) and r.rewards[1]==0 and r.episode_frames[1]==0
        for invalid in [[16,0],[-1,0],[1.5,2.]]:
            try:new.step(invalid);raise AssertionError('Invalid action accepted')
            except ValueError:pass
    finally:new.close()
    assert any(row['mode']=='classic_100m' for row in timeouts),'Need an actual native classic timeout fixture'
    root=Path(__file__).resolve().parents[2]
    sources=['games/qwop_lyihub/runtime.py','envs/qwop_lyihub/config.py','envs/qwop_lyihub/env.py','envs/qwop_lyihub/evaluate.py','envs/qwop_lyihub/__init__.py','envs/qwop_lyihub/state.py']
    result=dict(passed=True,repository=identity['repository'],upstream_commit=identity['commit'],dll_sha256=identity['dll_sha256'],
        adapter_source_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sources},
        upstream_sources_unmodified=True,original_api_reused=True,policy_encoding=policy_encoding,scalar_cases=rows,native_timeouts=timeouts,
        batched_autoreset_terminal_events=ends,active_mask_and_reset_passed=True,compared_transition_frames=total,
        elapsed_seconds=time.perf_counter()-started,scope='Original upstream DLL and C++/Python API reused; observation equals the selected fixed encoding of native observation; rewards/flags/score/time bit-exact against scalar and native batched API. Not a universal platform-independent proof.')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--policy-encoding',choices=ENCODINGS,default='raw_v0')
    a=p.parse_args();validate(a.output,a.policy_encoding)
