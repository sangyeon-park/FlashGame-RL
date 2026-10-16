"""Discarded CPU/CUDA calibration of the requested CleanRL rollout settings."""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import statistics
import time
import torch
from algorithms.registry import make_algorithm
from algorithms.ppo import PPOAgent
from configs.schema import PPOConfig,EnvConfig
from training.trainers.on_policy import train,set_seed
from runtime.memory import MemoryGate

def sync(device):
    if device=='cuda':torch.cuda.synchronize()

def run(output,baseline,frames):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    raw=json.loads((Path(baseline)/'config.json').read_text(encoding='utf8'))
    c=replace(PPOConfig(**raw['config']),num_envs=4,num_steps=128,num_minibatches=4,update_epochs=4)
    e=EnvConfig(**raw['env_config']);c.validate();e.validate();e.validate_training_objective(c)
    assert c.batch_size==512 and c.batch_size//c.num_minibatches==128
    assert torch.cuda.is_available(),'CUDA unavailable'
    torch.set_num_threads(1)
    gate=MemoryGate(output/'memory_gate.json');gate.wait()
    records=[]
    def save():
        summary={'scope':'Fresh discarded calibration only, never transferred to full training. Sequential ABBA CPU/CUDA; actual Chrome physics, collection, GAE, optimization and trainer logging. GPU sync only at update boundaries. Initialization and setup reported separately. Short-run extrapolation is not a completion guarantee.',
                 'config':c.to_dict(),'env_config':e.to_dict(),'gpu':torch.cuda.get_device_name(0),
                 'torch':torch.__version__,'frames_per_actual_trial':frames,'records':records}
        if records:
            summary['end_to_end_median_seconds_per_rollout']={d:statistics.median([r['steady_period_median'] for r in records if r['device']==d]) for d in ['cpu','cuda'] if any(r['device']==d for r in records)}
        (output/'report.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    for round_i in range(2):
      for device in (['cpu','cuda'] if round_i==0 else ['cuda','cpu']):
        gate.wait();set_seed(1)
        # Update-only comparison uses identical fixed CPU-generated data and initial weights.
        ref=make_algorithm(c,'cpu',game='qwop')
        g=torch.Generator().manual_seed(332)
        obs=torch.randn(c.num_steps,c.num_envs,c.observation_dim,generator=g)
        with torch.no_grad():
            act,log,_,val=ref.model.get_action_and_value(obs.reshape(-1,c.observation_dim))
        old_state={k:v.detach().clone() for k,v in ref.model.state_dict().items()}
        advantages=torch.randn(c.num_steps,c.num_envs,generator=g)
        returns=val.detach().reshape(c.num_steps,c.num_envs)+advantages
        del ref
        agent=make_algorithm(c,device,game='qwop');agent.model.load_state_dict(old_state)
        agent.obs_buf.copy_(obs.to(device));agent.actions_buf.copy_(act.reshape(c.num_steps,c.num_envs).to(device))
        agent.logprobs_buf.copy_(log.reshape(c.num_steps,c.num_envs).to(device));agent.values_buf.copy_(val.reshape(c.num_steps,c.num_envs).to(device))
        targets=(advantages.to(device),returns.to(device));kernel=[]
        for it in range(10):
            sync(device);start=time.perf_counter();agent.learn(targets);sync(device)
            if it>=2:kernel.append(time.perf_counter()-start)
        assert all(torch.isfinite(x).all() for x in agent.model.parameters())
        del agent;gc.collect()
        # Execute unmodified training updates/rollouts; all resulting weights are discarded.
        learn_original=PPOAgent.learn;timings=[];ends=[]
        def timed_learn(agent,targets):
            sync(device);start=time.perf_counter();result=learn_original(agent,targets);sync(device)
            end=time.perf_counter();timings.append(end-start);ends.append(end);return result
        PPOAgent.learn=timed_learn
        folder=output/f'round{round_i}_{device}_discarded'
        wall=time.perf_counter()
        try:
            result=train(c,e,frames,folder,'calibration',device,baseline_episodes=1,
                         timestep_unit='frames',evaluation_frame_interval=409600,
                         plasticity_frame_interval=40960,show_progress=False)
        finally:PPOAgent.learn=learn_original
        assert result['state']=='completed'
        periods=[ends[i]-ends[i-1] for i in range(3,len(ends))]
        record={'round':round_i,'device':device,'kernel_update_median':statistics.median(kernel),
                'steady_period_median':statistics.median(periods),'steady_period_samples':periods,
                'actual_update_median':statistics.median(timings[2:]),
                'actual_rollouts':len(ends),'training_elapsed':result['elapsed_seconds'],
                'wall_including_setup':time.perf_counter()-wall,
                'initial_model_sha256':json.loads((folder/'config.json').read_text(encoding='utf8'))['initial_model_sha256']}
        records.append(record);save();print(json.dumps(record),flush=True)
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    med={d:statistics.median([r['steady_period_median'] for r in records if r['device']==d]) for d in ['cpu','cuda']}
    summary=json.loads((output/'report.json').read_text(encoding='utf8'))
    summary['projection_29999104_frames_hours']={d:29999104/c.batch_size*t/3600 for d,t in med.items()}
    summary['selected_device']=min(med,key=med.get)
    summary['update_kernel_median']={d:statistics.median(r['kernel_update_median'] for r in records if r['device']==d) for d in ['cpu','cuda']}
    (output/'report.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps({k:summary[k] for k in ['selected_device','projection_29999104_frames_hours','update_kernel_median']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--baseline',required=True);p.add_argument('--frames',type=int,default=8192);a=p.parse_args()
    run(a.output,a.baseline,a.frames)
