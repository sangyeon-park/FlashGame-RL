"""Diagnose a completed FastTD3-keys actor on a fresh native trajectory.

This is read-only evaluation: no gradients, training, state injection or
checkpoint continuation. Gaussian sign-flip probabilities describe the action
adapter, not a measured success rate.
"""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from configs.schema import EnvConfig
from algorithms.off_policy import FastConfig, build_fast_actor
from training.evaluators.qwop import evaluate_qwop
from runtime.memory import MemoryGate, read, write


def exploration_statistics(mu,key_epsilon=0.):
    if not math.isfinite(key_epsilon) or not 0<=key_epsilon<=1:
        raise ValueError('Native key epsilon must be finite and in [0,1]')
    sigma=.001+(.4-.001)*(torch.arange(256)+.5)/256
    flips=.5*torch.erfc(mu.abs()[:,:,None]/(math.sqrt(2)*sigma[None,None,:]))
    any_flip=1-(1-flips).prod(dim=1)
    positive=torch.where(mu[:,:,None]>0,1-flips,flips)
    probabilities=[]
    for mask in range(16):
        components=torch.stack([positive[:,bit] if mask&(1<<bit) else 1-positive[:,bit] for bit in range(4)],dim=1)
        probabilities.append(components.prod(dim=1).mean(dim=1))
    probabilities=torch.stack(probabilities,dim=1)
    if not torch.allclose(probabilities.sum(1),torch.ones(len(mu)),atol=2e-6):
        raise RuntimeError('Native mask exploration probabilities must sum to one')
    mixture=(1-key_epsilon)*probabilities+key_epsilon/16
    return dict(expected_per_key_sign_flip_probability_under_public_uniform_std=float(flips.mean()),
        expected_any_key_sign_flip_probability_under_public_uniform_std=float(any_flip.mean()),
        per_key_sign_flip_probability=dict(zip(['Q','W','O','P'],flips.mean(dim=(0,2)).tolist())),
        per_key_fraction_abs_over_point95=dict(zip(['Q','W','O','P'],(mu.abs()>.95).float().mean(0).tolist())),
        expected_native_mask_probabilities=probabilities.mean(0).tolist(),
        mean_state_conditioned_native_mask_entropy=float(-(probabilities*probabilities.clamp_min(1e-30).log()).sum(1).mean()),
        native_uniform_key_epsilon=key_epsilon,
        expected_native_mask_probabilities_with_epsilon=mixture.mean(0).tolist(),
        mean_state_conditioned_native_mask_entropy_with_epsilon=float(-(mixture*mixture.clamp_min(1e-30).log()).sum(1).mean()),
        expected_any_key_sign_flip_probability_with_epsilon=(1-key_epsilon)*float(any_flip.mean())+key_epsilon*15/16,
        per_key_sign_flip_probability_with_epsilon=dict(zip(['Q','W','O','P'],
            ((1-key_epsilon)*flips.mean(dim=(0,2))+key_epsilon*.5).tolist())))


def diagnose(manifest_path):
    m=read(manifest_path);group=Path(m['group']);out=Path(m['jobs'][0]['output'])
    result=read(out/'results.json');launch=read(group/'launch_status.json')
    if result['state']!='completed' or launch['state']!='completed' or launch['exit_code']!=0:
        raise ValueError('Only a normally completed initial run can be diagnosed')
    c=FastConfig(**m['fast_offpolicy_config']);envc=EnvConfig(**m['jobs'][0]['env_config'])
    if c.algorithm!='fasttd3_keys' or envc.eval_episodes!=1:
        raise ValueError('This native trajectory diagnostic requires one FastTD3 greedy evaluation')
    torch.set_num_threads(1)
    gate=MemoryGate(group/'actor_diagnostic_memory_gate.json');gate.wait()
    checkpoint=out/'final.pt';model=build_fast_actor(c)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(saved['model_state_dict']);latents=[];norm_rms=[];norm_max=[];native_rows=[]
    def capture_native(module,inputs):
        # Exact engine feature layout: torso x/1000 -> meters via *100;
        # hurdle contact bits258:270 describe the twelve runner bodies.
        x=inputs[0][0].detach().cpu()
        native_rows.append([float(x[0])*100.,float(x[96]),float(x[104]),
                            float((x[258:270]>0).any()),float((x[244:256]>0).sum())])
    def capture(module,inputs,output):
        latents.append(output.detach().cpu().numpy().copy())
        norm_rms.append(float(inputs[0].square().mean().sqrt()))
        norm_max.append(float(inputs[0].abs().max()))
    handle=model.continuous.register_forward_hook(capture)
    native_handle=model.register_forward_pre_hook(capture_native)
    try:
        evaluated=evaluate_qwop(model,envc)
    finally:
        handle.remove();native_handle.remove()
    previous=read(group/'final_recheck.json')
    for key in ('frames','clear_rate','terminated','truncated','action_counts'):
        if evaluated[key]!=previous[key]:raise RuntimeError(f'Diagnostic changed native final replay: {key}')
    mu=torch.from_numpy(np.concatenate(latents))
    native=np.asarray(native_rows,dtype=np.float64)
    tail_native=native[-min(1000,len(native)):]
    motion=dict(columns=['torso_distance_m','hurdle_base_relative_m','hurdle_top_relative_m',
                         'any_runner_hurdle_contact','runner_ground_contact_count'],
        first_body_45m_frame=next((i+1 for i,x in enumerate(native[:,0]) if x>=45),None),
        first_body_50m_frame=next((i+1 for i,x in enumerate(native[:,0]) if x>=50),None),
        first_body_55m_frame=next((i+1 for i,x in enumerate(native[:,0]) if x>=55),None),
        runner_hurdle_contact_frame_count=int(native[:,3].sum()),
        last_1000_or_fewer_frames_count=len(tail_native),
        last_1000_or_fewer_body_range_m=float(np.ptp(tail_native[:,0])),
        last_1000_or_fewer_body_displacement_m=float(tail_native[-1,0]-tail_native[0,0]),
        last_1000_or_fewer_hurdle_contact_fraction=float(tail_native[:,3].mean()),
        qualification='Actual native pre-action observations on final greedy trajectory, not a saved intermediate policy. Contact alone does not prove why the policy stalled.')
    epsilon_fraction=min(1.,result['global_step']/(c.total_timesteps*c.td3_key_epsilon_fraction))
    key_epsilon=c.td3_key_epsilon_initial+(c.td3_key_epsilon_final-c.td3_key_epsilon_initial)*epsilon_fraction
    # Midpoint integration over the public episode-reset Uniform(std_min,std_max).
    # All four keys share an environment's noise scale; integrate after taking
    # their conditional independent Gaussian probabilities.
    analysis=dict(algorithm=c.algorithm,checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),evaluation=evaluated,
        native_frames_reproduced=True,latent_abs_mean=float(mu.abs().mean()),
        latent_abs_min=float(mu.abs().min()),latent_abs_max=float(mu.abs().max()),
        latent_fraction_abs_over_point95=float((mu.abs()>.95).float().mean()),
        latent_fraction_abs_under_point01=float((mu.abs()<.01).float().mean()),
        normalized_observation_rms_mean=sum(norm_rms)/len(norm_rms),
        normalized_observation_abs_max=max(norm_max),
        **exploration_statistics(mu,key_epsilon),native_motion=motion,
        qualification='Single greedy original-start trajectory. Sign-flip probabilities integrate public Gaussian exploration at these states; they do not describe all training states or an empirical game success rate.')
    write(group/'actor_diagnostic_final.json',analysis)
    np.savez_compressed(group/'actor_latent_final.npz',latent=mu.numpy(),normalized_obs_rms=norm_rms,
                        normalized_obs_abs_max=norm_max,native_motion=native)
    print(json.dumps({k:v for k,v in analysis.items() if k!='evaluation'},ensure_ascii=False))
    return analysis


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True)
    diagnose(parser.parse_args().manifest)
