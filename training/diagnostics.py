"""Bounded on-policy loss-gradient diagnostics; no optimizer or RNG mutation."""

from runtime.paths import PROJECT_ROOT, resource_path
import numpy as np
import torch

from algorithms.ppo import clipped_losses


def loss_interference(agent,targets,sample_size=256,seed=10010):
    candidates=(np.arange(agent.config.batch_size) if agent.valid_buf is None else
                agent.valid_buf.flatten().nonzero().flatten().cpu().numpy())
    count=min(sample_size,len(candidates))
    if count<2:return dict(state='skipped',reason='fewer than2 samples')
    indices=np.random.default_rng(seed).choice(candidates,count,replace=False)
    obs=agent.obs_buf.reshape(-1,agent.config.observation_dim)[indices]
    actions=agent.actions_buf.flatten()[indices]
    _,logprob,entropy,values=agent.model.get_action_and_value(obs,actions)
    advantages,returns=targets
    losses=clipped_losses(logprob,agent.logprobs_buf.flatten()[indices],entropy,values,
        agent.values_buf.flatten()[indices],advantages.flatten()[indices],returns.flatten()[indices],agent.config)
    parameters=tuple(agent.model.linear.parameters())
    parts={'policy':losses[1],'value':agent.config.vf_coef*losses[2],
           'entropy_unscaled':-losses[3]}
    vectors={}
    for index,(name,loss) in enumerate(parts.items()):
        gradients=torch.autograd.grad(loss,parameters,retain_graph=index<len(parts)-1)
        vector=torch.cat([gradient.flatten() for gradient in gradients]).detach()
        if not torch.isfinite(vector).all():raise ValueError('Nonfinite on-policy gradient diagnostic')
        vectors[name]=vector
    norms={name:float(vector.norm()) for name,vector in vectors.items()}
    cosine=lambda other:(float(torch.dot(vectors['policy'],vectors[other])/
        (norms['policy']*norms[other])) if norms['policy']*norms[other]>0 else None)
    return dict(state='measured',samples=count,sampling='256 observations from the latest on-policy rollout; local RNG',
        shared_trunk_gradient_norms=norms,scaled_entropy_gradient_norm=agent.config.ent_coef*norms['entropy_unscaled'],
        reference_entropy_0_01_gradient_norm=.01*norms['entropy_unscaled'],
        policy_value_gradient_cosine=cosine('value'),policy_entropy_gradient_cosine=cosine('entropy_unscaled'),
        value_to_policy_norm_ratio=norms['value']/norms['policy'] if norms['policy']>0 else None,
        qualification='One256-state subset, before update. These gradient comparisons do not establish the cause of a whole training trajectory.')
