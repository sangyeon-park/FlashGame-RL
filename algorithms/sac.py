"""CleanRL SAC-discrete equations adapted to bounded float32 vector observations.

Reference: CleanRL sac_atari.py, commit004f8a086a892a2a180f4dd332b90d83a968aa7a.
Actor/temperature losses intentionally retain its mean over batch AND actions.
No existing checkpoint is accepted by the learner constructor.
"""

from dataclasses import dataclass,asdict
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical








def events(before,after,frequency,learning_starts):
    """CleanRL zero-based event indices, even when128 transitions arrive together."""
    first=max(before,learning_starts+1);first=((first+frequency-1)//frequency)*frequency
    return range(first,after,frequency)


def replay_transition(obs,result,actions,timeout_as_terminal=True):
    """Use terminal final observation, not autoreset observation, for both endings.

    The completion-time task uses absorbing timeout failures. Progress tasks
    instead bootstrap a timeout's final observation, matching PPO/PQN semantics.
    """
    ended=result.terminated|result.truncated
    dones=ended if timeout_as_terminal else result.terminated
    following=result.obs.clone()
    if ended.any():
        # Native QWOP may omit final_obs for true terminations, where a zero
        # observation is equivalent because bootstrap is zero. A continuing
        # timeout must retain the actual final observation, never the reset state.
        if result.final_obs is None and not timeout_as_terminal and (result.truncated&~result.terminated).any():
            raise ValueError('Bootstrapped timeout requires its final observation')
        following[ended]=0 if result.final_obs is None else result.final_obs[ended]
    return tuple(x.detach().cpu().numpy() for x in [obs,following,actions,result.rewards,dones])


from algorithms.interfaces import ReplayAlgorithm

class SACAgent(ReplayAlgorithm):
    def __init__(self,config,device,*,networks=None):
        config.validate();self.config=config;self.device=torch.device(device)
        from models.registry import build_training_networks
        networks=build_training_networks(config,self.device) if networks is None else networks
        for name in ('actor','q1','q2','t1','t2'):setattr(self,name,networks[name])
        self.t1.load_state_dict(self.q1.state_dict());self.t2.load_state_dict(self.q2.state_dict())
        self.q_optimizer=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=config.q_lr,eps=1e-4)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=config.policy_lr,eps=1e-4)
        self.log_alpha=torch.zeros(1,requires_grad=True,device=self.device)
        self.alpha_optimizer=torch.optim.Adam([self.log_alpha],lr=config.q_lr,eps=1e-4)
        self.target_entropy=config.target_entropy_scale*math.log(config.action_dim)
        self.alpha=1. if config.autotune else config.alpha;self.updates=0;self.target_updates=0
    def update(self,data):
        obs,next_obs,actions,rewards,dones=data;c=self.config
        with torch.no_grad():
            _,logp,p=self.actor.get_action(next_obs)
            value=(p*(torch.minimum(self.t1(next_obs),self.t2(next_obs))-self.alpha*logp)).sum(1)
            target=rewards+(1-dones.float())*c.gamma*value
        q1=self.q1(obs).gather(1,actions.long().view(-1,1)).flatten()
        q2=self.q2(obs).gather(1,actions.long().view(-1,1)).flatten()
        l1=F.mse_loss(q1,target);l2=F.mse_loss(q2,target)
        self.q_optimizer.zero_grad();(l1+l2).backward();self.q_optimizer.step()
        _,logp,p=self.actor.get_action(obs)
        with torch.no_grad():minimum=torch.minimum(self.q1(obs),self.q2(obs))
        actor_loss=(p*(self.alpha*logp-minimum)).mean()
        self.actor_optimizer.zero_grad();actor_loss.backward();self.actor_optimizer.step()
        alpha_loss=torch.zeros((),device=self.device)
        if c.autotune:
            alpha_loss=(p.detach()*(-self.log_alpha.exp()*(logp+self.target_entropy).detach())).mean()
            self.alpha_optimizer.zero_grad();alpha_loss.backward();self.alpha_optimizer.step()
            self.alpha=self.log_alpha.exp().item()
        finite=torch.stack([l1.detach(),l2.detach(),actor_loss.detach(),alpha_loss.detach()])
        if not torch.isfinite(finite).all() or not math.isfinite(self.alpha):raise RuntimeError('Nonfinite SAC loss/temperature')
        self.updates+=1
        return dict(qf1_loss=l1.detach(),qf2_loss=l2.detach(),actor_loss=actor_loss.detach(),alpha_loss=alpha_loss.detach(),
            alpha=self.alpha,policy_entropy=(-(p.detach()*logp.detach()).sum(1)).mean(),qf1_values=q1.detach().mean(),qf2_values=q2.detach().mean())
    @torch.no_grad()
    def update_targets(self):
        for network,target in [(self.q1,self.t1),(self.q2,self.t2)]:
            for p,t in zip(network.parameters(),target.parameters()):t.mul_(1-self.config.tau).add_(p,alpha=self.config.tau)
        self.target_updates+=1

from configs.off_policy import SACConfig
from models.sac import SACActor
from algorithms.buffers.sac import Replay
