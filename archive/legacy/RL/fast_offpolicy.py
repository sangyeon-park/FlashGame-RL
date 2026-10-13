"""Research adaptations, NOT reproductions of continuous-control paper results.

FlashSAC-discrete preserves QWOP's categorical action space. FastTD3-keys uses
the original continuous actor/critic with four latent signs mapped to Q/W/O/P.
Both start fresh, retain native physics and use the existing completion reward.
Pinned official sources and MIT licenses live in reference/fast_offpolicy/.
"""
from dataclasses import dataclass, asdict
import copy
import importlib.util
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .flash_layers import (FlashSACEmbedder, FlashSACBlock, UnitRMSNorm, UnitLinear,
    EnsembleFlashSACEmbedder, EnsembleFlashSACBlock, EnsembleUnitRMSNorm,
    EnsembleUnitLinear)


@dataclass(frozen=True)
class FastConfig:
    algorithm: str = 'flashsac_discrete'
    total_timesteps: int = 5_000_000
    num_envs: int = 128
    seed: int = 1
    observation_dim: int = 288
    action_dim: int = 16
    buffer_size: int = 1_000_000
    batch_size: int = 2048
    learning_starts: int = 100_000
    # Flash GPU script: 2 updates per 1024 transitions, aggregated from 8x128.
    collect_frames: int = 1024
    updates_per_collect: int = 2
    gamma: float = .99
    tau: float = .01
    policy_frequency: int = 2
    actor_hidden: int = 128
    critic_hidden: int = 256
    num_blocks: int = 2
    num_atoms: int = 101
    v_min: float = -5.
    v_max: float = 5.
    lr: float = 3e-4
    lr_end: float = 1.5e-4
    initial_alpha: float = .01
    # Adaptation: Gaussian sigma .15 has no categorical entropy equivalent.
    categorical_entropy_scale: float = .89
    noise_zeta: float = 2.
    noise_max_repeat: int = 16
    normalize_reward: bool = True
    fp32: bool = True
    eval_interval_frames: int = 100_000
    # Explicit QWOP objective adaptation, disabled for the public-default preset.
    completion_aligned: bool = False
    completion_horizon: int = 7500
    entropy_time_fraction: float = .1
    entropy_anneal_fraction: float = .5
    # Native-key exploration adaptation, disabled in the public-default preset.
    td3_key_epsilon_initial: float = 0.
    td3_key_epsilon_final: float = 0.
    td3_key_epsilon_fraction: float = .1

    @classmethod
    def td3(cls, **overrides):
        # HumanoidBench BaseArgs, with CPU transition replay capped at 1M.
        return cls(**dict(dict(algorithm='fasttd3_keys', batch_size=32768,
            learning_starts=1408, collect_frames=128, updates_per_collect=2,
            tau=.1, actor_hidden=512, critic_hidden=1024, v_min=-250.,
            v_max=250., lr_end=3e-4, normalize_reward=False), **overrides))

    def to_dict(self): return asdict(self)
    def validate(self):
        if self.algorithm not in ('flashsac_discrete','fasttd3_keys'): raise ValueError('Unknown adaptation')
        for name,bound in dict(num_envs=128,observation_dim=288,action_dim=16,
            buffer_size=1_000_000,batch_size=32768,total_timesteps=30_000_000,
            actor_hidden=512,critic_hidden=1024,num_blocks=2,num_atoms=101).items():
            v=getattr(self,name)
            if type(v) is not int or not 1<=v<=bound: raise ValueError(name)
        if self.action_dim!=16 or self.observation_dim!=288: raise ValueError('Native QWOP dimensions required')
        if self.collect_frames%self.num_envs or self.updates_per_collect<1: raise ValueError('Collection schedule')
        if self.batch_size>self.buffer_size or self.learning_starts<1: raise ValueError('Replay/warmup')
        if not 0<=self.gamma<=1 or not 0<self.tau<=1 or self.v_min>=self.v_max: raise ValueError('Bellman parameters')
        if not math.isfinite(self.categorical_entropy_scale) or not 0<=self.categorical_entropy_scale<=1:
            raise ValueError('Categorical entropy scale must be a finite fraction of maximum entropy')
        if not 0<=self.td3_key_epsilon_final<=self.td3_key_epsilon_initial<=1 or not 0<self.td3_key_epsilon_fraction<=1:
            raise ValueError('Native-key epsilon schedule')
        if self.td3_key_epsilon_initial and self.algorithm!='fasttd3_keys':
            raise ValueError('Native-key epsilon is a TD3 adapter option')
        if not self.fp32: raise ValueError('Audited local profile uses FP32; AMP/compile not measured')
        if self.completion_aligned:
            if self.algorithm!='flashsac_discrete' or self.gamma!=1 or self.normalize_reward:
                raise ValueError('Completion alignment requires Flash discrete, gamma1 and fixed raw reward scale')
            if self.completion_horizon!=7500 or not 0<=self.entropy_time_fraction<=.1 or not 0<self.entropy_anneal_fraction<=1:
                raise ValueError('Finite completion entropy bound')


def collect_events(before, after, c):
    """Integer physical-frame clocks, independent of env batch shape."""
    return sum(i>c.learning_starts for i in range(
        ((before//c.collect_frames)+1)*c.collect_frames,after+1,c.collect_frames)) * c.updates_per_collect


def project_distribution(probabilities, values, low, high):
    """C51 projection, conserving mass including exact support endpoints."""
    atoms=probabilities.shape[-1];flat_p=probabilities.reshape(-1,atoms)
    b=(values.clamp(low,high)-low)/((high-low)/(atoms-1))
    b=b.reshape(-1,atoms);lower=b.floor().long();upper=(lower+1).clamp(max=atoms-1)
    frac=b-lower.float();out=torch.zeros_like(flat_p)
    out.scatter_add_(1,lower,flat_p*(1-frac));out.scatter_add_(1,upper,flat_p*frac)
    return out.reshape(probabilities.shape)


@torch.no_grad()
def normalize_weights(model):
    for m in model.modules():
        if hasattr(m,'normalize_parameters'):m.normalize_parameters()


class FlashActor(nn.Module):
    def __init__(self,c):
        super().__init__();self.embedder=FlashSACEmbedder(288,c.actor_hidden)
        self.encoder=nn.ModuleList([FlashSACBlock(c.actor_hidden) for _ in range(c.num_blocks)])
        self.post_norm=UnitRMSNorm(c.actor_hidden);self.head=UnitLinear(c.actor_hidden,16)
        self.bias=nn.Parameter(torch.zeros(16));normalize_weights(self)
    def logits(self,x,training=False):
        x=self.embedder(x.float(),training)
        for block in self.encoder:x=block(x,training)
        return self.head(self.post_norm(x))+self.bias
    def forward(self,x):return self.logits(x,False)


class FlashCritic(nn.Module):
    def __init__(self,c):
        super().__init__();self.atoms=c.num_atoms
        self.embedder=EnsembleFlashSACEmbedder(2,288,c.critic_hidden)
        self.encoder=nn.ModuleList([EnsembleFlashSACBlock(2,c.critic_hidden) for _ in range(c.num_blocks)])
        self.post_norm=EnsembleUnitRMSNorm(2,c.critic_hidden)
        self.head=EnsembleUnitLinear(2,c.critic_hidden,16*c.num_atoms)
        self.bias=nn.Parameter(torch.zeros(2,16*c.num_atoms));normalize_weights(self)
    def forward(self,x,training=False):
        x=self.embedder(x.float().unsqueeze(0).expand(2,-1,-1),training)
        for block in self.encoder:x=block(x,training)
        return (self.head(self.post_norm(x))+self.bias[:,None]).reshape(2,-1,16,self.atoms)


class RewardScale:
    """Official running-return variance/max scale, reset using native done masks."""
    def __init__(self,c):
        self.gamma=c.gamma;self.limit=c.v_max;self.returns=np.zeros(c.num_envs,np.float64)
        self.count=0.;self.mean=0.;self.var=1.;self.maximum=0.
    def observe(self,rewards,dones):
        self.returns=self.gamma*(~np.asarray(dones))*self.returns+np.asarray(rewards)
        x=self.returns;delta=x.mean()-self.mean;new=self.count+len(x)
        m2=self.var*(self.count+1e-8)+x.var()*len(x)+delta**2*self.count*len(x)/new
        self.mean+=delta*len(x)/new;self.var=m2/new;self.count=new
        self.maximum=max(self.maximum,float(np.abs(x).max()))
    @property
    def denominator(self):return max(math.sqrt(self.var+1e-8),self.maximum/self.limit)


class FlashAgent:
    def __init__(self,c,device):
        c.validate();self.config=c;self.device=torch.device(device);self.updates=0
        self.actor=FlashActor(c).to(device);self.q=FlashCritic(c).to(device)
        self.target=copy.deepcopy(self.q);self.support=torch.linspace(c.v_min,c.v_max,c.num_atoms,device=device)
        self.log_alpha=nn.Parameter(torch.tensor(math.log(c.initial_alpha),device=device))
        fused=self.device.type=='cuda'
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=c.lr,fused=fused)
        self.qo=torch.optim.Adam(self.q.parameters(),lr=c.lr,fused=fused)
        self.to=torch.optim.Adam([self.log_alpha],lr=c.lr,fused=fused)
        self.reward_scale=RewardScale(c)
        self.noise=None;self.remaining=None;self.interaction_frames=0;self.diagnostics={}
    def entropy_coefficient(self):
        c=self.config
        if not c.completion_aligned:return self.log_alpha.exp().detach()
        fraction=max(0.,1-self.interaction_frames/(c.total_timesteps*c.entropy_anneal_fraction))
        return torch.tensor(c.entropy_time_fraction*fraction/(c.completion_horizon*math.log(c.action_dim)),device=self.device)
    @torch.no_grad()
    def act(self,obs,dones=None):
        # Categorical counterpart of repeated Gaussian noise: hold Gumbel noise,
        # recompute logits each frame. This is not action repeat or paper Gaussian noise.
        n=len(obs)
        if self.noise is None:
            self.noise=torch.zeros(n,16,device=self.device);self.remaining=torch.zeros(n,device=self.device,dtype=torch.long)
        reset=self.remaining<=0
        if dones is not None:reset=reset|dones.to(self.device)
        noise=-torch.log(-torch.log(torch.rand_like(self.noise).clamp(1e-6,1-1e-6)))
        k=torch.arange(1,self.config.noise_max_repeat+1,device=self.device).float()
        repeat=torch.multinomial(k.pow(-self.config.noise_zeta),n,replacement=True)+1
        self.noise=torch.where(reset[:,None],noise,self.noise)
        self.remaining=torch.where(reset,repeat,self.remaining)-1
        action=(self.actor(obs)+self.noise).argmax(1)
        return action,action
    def update(self,data):
        obs,nxt,actions,rewards,dones=data;c=self.config;n=len(obs)
        if c.normalize_reward:rewards=rewards/self.reward_scale.denominator
        combined=torch.cat([obs,nxt])
        with torch.no_grad():
            lp=F.log_softmax(self.actor(nxt),-1);p=lp.exp();alpha=self.entropy_coefficient()
            backup_entropy=-(p*lp).sum(-1)
            discounted_entropy_bonus=(lp.new_zeros(()) if c.completion_aligned else
                c.gamma*alpha*((~dones).float()*backup_entropy).mean())
            z=F.softmax(self.target(combined,True)[:,n:],-1)
            q=(z*self.support).sum(-1);which=q.argmin(0)
            chosen=z.gather(0,which[None,:,:,None].expand(1,n,16,c.num_atoms)).squeeze(0)
            # Reward-only backup learns completion return; entropy is solely an
            # annealed actor optimization aid in completion-aligned mode.
            entropy_term=torch.zeros_like(lp[:,:,None]) if c.completion_aligned else alpha*lp[:,:,None]
            values=rewards[:,None,None]+(~dones).float()[:,None,None]*c.gamma*(self.support[None,None,:]-entropy_term)
            target=(project_distribution(chosen,values,c.v_min,c.v_max)*p[:,:,None]).sum(1)
            outside_mass=(chosen*p[:,:,None]*((values<c.v_min)|(values>c.v_max))).sum()/n
        logits=self.q(combined,True)[:,:n]
        selected=logits.gather(2,actions[None,:,None,None].long().expand(2,n,1,c.num_atoms)).squeeze(2)
        qloss=-(target[None]*F.log_softmax(selected,-1)).sum(-1).mean()
        if (self.updates+1)%20==0:
            with torch.no_grad():
                infer_q=(F.softmax(self.q(obs,False),-1)*self.support).sum(-1)
                infer_selected=infer_q.gather(2,actions[None,:,None].long().expand(2,n,1)).squeeze(-1)
                train_mean=(F.softmax(selected,-1)*self.support).sum(-1)
                self.diagnostics['q_train_inference_gap']=(train_mean-infer_selected).abs().mean()
        self.qo.zero_grad(set_to_none=True);qloss.backward();self.qo.step();normalize_weights(self.q)
        self.updates+=1;metrics={'critic_loss':qloss.detach()}
        if self.updates%c.policy_frequency==0:
            lp=F.log_softmax(self.actor.logits(combined,True)[:n],-1);p=lp.exp()
            with torch.no_grad():q=(F.softmax(self.q(obs,False),-1)*self.support).sum(-1).min(0).values
            loss=(p*(alpha*lp-q)).sum(-1).mean()
            self.ao.zero_grad(set_to_none=True);loss.backward();self.ao.step();normalize_weights(self.actor)
            entropy=-(p.detach()*lp.detach()).sum(-1).mean()
            if not c.completion_aligned:
                tloss=self.log_alpha.exp()*(entropy-c.categorical_entropy_scale*math.log(16))
                self.to.zero_grad(set_to_none=True);tloss.backward();self.to.step()
            metrics.update(actor_loss=loss.detach(),policy_entropy=entropy,alpha=self.entropy_coefficient())
        with torch.no_grad():
            prediction=(F.softmax(selected,-1)*self.support).sum(-1)
            target_mean=(target*self.support).sum(-1)
            metrics.update(q_mean=prediction.mean(),q_min=prediction.min(),q_max=prediction.max(),
                target_q_mean=target_mean.mean(),td_mean_abs=(prediction-target_mean).abs().mean(),
                target_boundary_mass=(target[:,0]+target[:,-1]).mean(),
                projected_outside_mass=outside_mass,
                reward_mean=rewards.mean(),reward_abs_max=rewards.abs().max(),
                replay_done_rate=dones.float().mean(),reward_denominator=lp.new_tensor(self.reward_scale.denominator if c.normalize_reward else 1.),
                backup_policy_entropy=backup_entropy.mean(),discounted_backup_entropy_bonus=discounted_entropy_bonus)
            if self.updates%20==0:
                infer_lp=F.log_softmax(self.actor(obs),-1)
                self.diagnostics['actor_entropy_inference']=-(infer_lp.exp()*infer_lp).sum(-1).mean()
            metrics.update(self.diagnostics)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()),list(self.q.parameters()),c.tau)
        budget_updates=max(1,c.total_timesteps//c.collect_frames*c.updates_per_collect)
        lr=c.lr_end+(c.lr-c.lr_end)*.5*(1+math.cos(math.pi*min(1,self.updates/budget_updates)))
        for opt in (self.ao,self.qo,self.to):
            for group in opt.param_groups:group['lr']=lr
        if not torch.isfinite(torch.stack(list(metrics.values()))).all():raise RuntimeError('Nonfinite Flash adaptation')
        return metrics


def _td3_module():
    path=Path(__file__).parent/'reference/fast_offpolicy/fasttd3/fast_td3/fast_td3.py'
    spec=importlib.util.spec_from_file_location('qwop_pinned_fast_td3',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def key_mask(latent):
    """Only original key masks reach native game; Q/W/O/P are bits0/1/2/3."""
    return ((latent>0).long()*torch.tensor([1,2,4,8],device=latent.device)).sum(-1)


class TD3Actor(nn.Module):
    def __init__(self,c):
        super().__init__();self.continuous=_td3_module().Actor(288,4,c.num_envs,.01,c.actor_hidden,
            std_min=.001,std_max=.4)
        self.register_buffer('obs_mean',torch.zeros(288));self.register_buffer('obs_var',torch.ones(288))
        self.register_buffer('obs_count',torch.tensor(1e-4))
    @torch.no_grad()
    def observe(self,x):
        count=len(x);delta=x.mean(0)-self.obs_mean;total=self.obs_count+count
        v=(self.obs_var*self.obs_count+x.var(0,unbiased=False)*count+delta.square()*self.obs_count*count/total)/total
        self.obs_mean.add_(delta*count/total);self.obs_var.copy_(v);self.obs_count.copy_(total)
    def normalized(self,x):return (x.float()-self.obs_mean)/torch.sqrt(self.obs_var+1e-8)
    def forward(self,x):return F.one_hot(key_mask(self.continuous(self.normalized(x))),16).float()


class TD3Agent:
    def __init__(self,c,device):
        c.validate();self.config=c;self.device=torch.device(device);self.updates=0;self.interaction_frames=0
        self.actor=TD3Actor(c).to(device)
        self.q=_td3_module().Critic(n_obs=288,n_act=4,num_atoms=c.num_atoms,v_min=c.v_min,
            v_max=c.v_max,hidden_dim=c.critic_hidden,sim_type='',sim_dimension=64,seq_len=8).to(device)
        self.target=copy.deepcopy(self.q)
        self.ao=torch.optim.AdamW(self.actor.continuous.parameters(),lr=c.lr,weight_decay=.1)
        self.qo=torch.optim.AdamW(self.q.parameters(),lr=c.lr,weight_decay=.1)
        self.reward_scale=None
    def key_epsilon(self):
        c=self.config
        fraction=min(1.,self.interaction_frames/(c.total_timesteps*c.td3_key_epsilon_fraction))
        return c.td3_key_epsilon_initial+(c.td3_key_epsilon_final-c.td3_key_epsilon_initial)*fraction
    @torch.no_grad()
    def act(self,obs,dones=None):
        self.actor.observe(obs)
        if dones is not None:dones=dones.to(self.device)
        latent=self.actor.continuous.explore(self.actor.normalized(obs),dones).clamp(-1,1)
        if self.config.td3_key_epsilon_initial:
            random_choice=torch.rand(len(obs),device=obs.device)<self.key_epsilon()
            uniform_latent=torch.rand_like(latent)*2-1
            latent=torch.where(random_choice[:,None],uniform_latent,latent)
        return key_mask(latent),latent
    def update(self,data):
        obs,nxt,actions,rewards,dones=data;c=self.config
        obs=self.actor.normalized(obs);nxt=self.actor.normalized(nxt)
        with torch.no_grad():
            act=(self.actor.continuous(nxt)+(torch.randn_like(actions)*.001).clamp(-.5,.5)).clamp(-1,1)
            p1,p2=self.target.projection(nxt,act,rewards,(~dones).float(),torch.full_like(rewards,c.gamma))
            p=torch.where((self.target.get_value(p1)<self.target.get_value(p2))[:,None],p1,p2)
        q1,q2=self.q(obs,actions)
        with torch.no_grad():prediction=torch.minimum(self.q.get_value(q1.softmax(-1)),self.q.get_value(q2.softmax(-1)))
        loss=-(p*F.log_softmax(q1,-1)).sum(-1).mean()-(p*F.log_softmax(q2,-1)).sum(-1).mean()
        self.qo.zero_grad(set_to_none=True);loss.backward();self.qo.step();self.updates+=1
        metrics={'critic_loss':loss.detach()}
        if self.updates%c.policy_frequency==0:
            self.q.requires_grad_(False)
            q1,q2=self.q(obs,self.actor.continuous(obs))
            aloss=-torch.minimum(self.q.get_value(q1.softmax(-1)),self.q.get_value(q2.softmax(-1))).mean()
            self.ao.zero_grad(set_to_none=True);aloss.backward();self.ao.step();self.q.requires_grad_(True)
            metrics['actor_loss']=aloss.detach()
        with torch.no_grad():torch._foreach_lerp_(list(self.target.parameters()),list(self.q.parameters()),c.tau)
        with torch.no_grad():
            target_mean=self.target.get_value(p)
            metrics.update(q_mean=prediction.mean(),q_min=prediction.min(),q_max=prediction.max(),
                target_q_mean=target_mean.mean(),td_mean_abs=(prediction-target_mean).abs().mean(),
                target_boundary_mass=(p[:,0]+p[:,-1]).mean(),reward_mean=rewards.mean(),
                reward_abs_max=rewards.abs().max(),replay_done_rate=dones.float().mean(),
                latent_abs_mean=actions.abs().mean(),latent_near_key_threshold=(actions.abs()<.01).float().mean())
            if c.td3_key_epsilon_initial:
                metrics['native_key_epsilon']=rewards.new_tensor(self.key_epsilon())
        if not torch.isfinite(torch.stack(list(metrics.values()))).all():raise RuntimeError('Nonfinite TD3 adaptation')
        return metrics


class FastReplay:
    """Bounded CPU replay. Uniform transition sampling, not per-world sample batches."""
    def __init__(self,c,capacity=None):
        self.capacity=capacity or c.buffer_size;self.position=self.size=0;self.rng=np.random.default_rng(c.seed)
        if not 1<=self.capacity<=1_000_000:raise ValueError('Replay cap')
        self.obs=np.zeros((self.capacity,288),np.float32);self.next=np.zeros_like(self.obs)
        self.actions=np.zeros((self.capacity,4),np.float32) if c.algorithm=='fasttd3_keys' else np.zeros(self.capacity,np.int64)
        self.rewards=np.zeros(self.capacity,np.float32);self.dones=np.zeros(self.capacity,np.bool_)
        for array in (self.obs,self.next,self.actions,self.rewards,self.dones):array.fill(0)
    @property
    def nbytes(self):return sum(a.nbytes for a in [self.obs,self.next,self.actions,self.rewards,self.dones])
    def add(self,obs,nxt,actions,rewards,dones):
        arrays=[np.asarray(x) for x in (obs,nxt,actions,rewards,dones)];n=len(obs)
        if n>self.capacity or any(v.shape!=a[:n].shape for v,a in zip(arrays,[self.obs,self.next,self.actions,self.rewards,self.dones])):
            raise ValueError('Transition shapes')
        if any(not np.isfinite(v).all() for v in arrays):raise ValueError('Nonfinite transition')
        idx=(np.arange(n)+self.position)%self.capacity
        for a,v in zip([self.obs,self.next,self.actions,self.rewards,self.dones],arrays):a[idx]=v
        self.position=(self.position+n)%self.capacity;self.size=min(self.size+n,self.capacity)
    def sample(self,count,device):
        if not self.size or not 1<=count<=32768:raise ValueError('Sample bound')
        idx=self.rng.integers(0,self.size,count)
        return tuple(torch.as_tensor(a[idx],device=device) for a in [self.obs,self.next,self.actions,self.rewards,self.dones])


def build_fast_agent(c,device):return FlashAgent(c,device) if c.algorithm=='flashsac_discrete' else TD3Agent(c,device)
def build_fast_actor(c):return FlashActor(c) if c.algorithm=='flashsac_discrete' else TD3Actor(c)
