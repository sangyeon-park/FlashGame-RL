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


@dataclass(frozen=True)
class SACConfig:
    algorithm: str = 'sac'
    total_timesteps: int = 5_000_000
    buffer_size: int = 1_000_000
    gamma: float = .99
    tau: float = 1.
    batch_size: int = 64
    learning_starts: int = 20_000
    policy_lr: float = 3e-4
    q_lr: float = 3e-4
    # User override: one update per newly collected transition after warmup.
    update_frequency: int = 1
    target_network_frequency: int = 8000
    alpha: float = .2
    autotune: bool = True
    target_entropy_scale: float = .89
    seed: int = 1
    torch_deterministic: bool = True
    hidden_size: int = 512
    actor_output_gain: float = .01
    layer_norm: bool = False
    observation_dim: int = 288
    action_dim: int = 16
    num_envs: int = 128
    eval_interval_frames: int = 100_000

    def to_dict(self):return asdict(self)
    def validate(self):
        if self.algorithm!='sac' or self.layer_norm:raise ValueError('SAC vector baseline has no LayerNorm')
        bounds={'buffer_size':1_000_000,'batch_size':512,'hidden_size':512,'observation_dim':288,
                'action_dim':16,'num_envs':128,'total_timesteps':30_000_000}
        for key,bound in bounds.items():
            value=getattr(self,key)
            if type(value) is not int or not 1<=value<=bound:raise ValueError(f'Invalid bounded{key}')
        if self.batch_size>self.buffer_size:raise ValueError('Batch exceeds replay capacity')
        for key in ['learning_starts','update_frequency','target_network_frequency','eval_interval_frames']:
            value=getattr(self,key)
            if type(value) is not int or value<1:raise ValueError(f'Invalid{key}')
        if self.target_network_frequency%self.update_frequency:raise ValueError('Target events must be update events')
        for key in ['policy_lr','q_lr','alpha']:
            value=getattr(self,key)
            if not math.isfinite(value) or value<=0:raise ValueError(f'Invalid{key}')
        if not math.isfinite(self.actor_output_gain) or not 0<self.actor_output_gain<=1:
            raise ValueError('Invalid policy-head initialization gain')
        if not 0<=self.gamma<=1 or not 0<self.tau<=1 or not 0<self.target_entropy_scale<=1:
            raise ValueError('Invalid discount/target parameters')


class SACActor(nn.Module):
    def __init__(self,hidden_size=512,observation_dim=288,action_dim=16,output_gain=1.):
        super().__init__()
        self.fc1=nn.Linear(observation_dim,hidden_size);self.fc2=nn.Linear(hidden_size,hidden_size)
        self.fc_logits=nn.Linear(hidden_size,action_dim)
        for layer in [self.fc1,self.fc2,self.fc_logits]:
            nn.init.kaiming_normal_(layer.weight);nn.init.constant_(layer.bias,0.)
        # Task adaptation: vector states include large obstacle/cache features.
        # Scale only the new actor's initial head, not its inputs or critic.
        with torch.no_grad():self.fc_logits.weight.mul_(output_gain)
    def forward(self,x):return self.fc_logits(F.relu(self.fc2(F.relu(self.fc1(x.float())))))
    def get_action(self,x):
        logits=self(x);distribution=Categorical(logits=logits)
        return distribution.sample(),F.log_softmax(logits,dim=1),distribution.probs


class Replay:
    """Fixed capacity in CPU RAM, never retained physics worlds or autograd graphs."""
    def __init__(self,capacity,dim,seed=1):
        if type(capacity) is not int or not 1<=capacity<=1_000_000 or not 1<=dim<=288:
            raise ValueError('Replay exceeds tested allocation bound')
        self.capacity=capacity;self.dim=dim;self.position=self.size=0;self.rng=np.random.default_rng(seed)
        self.obs=np.empty((capacity,dim),np.float32);self.next=np.empty_like(self.obs)
        self.actions=np.empty(capacity,np.int64);self.rewards=np.empty(capacity,np.float32);self.dones=np.empty(capacity,np.bool_)
        # Touch the full allocation during protected preflight; np.empty alone
        # can conceal the eventual resident-memory cost on some hosts.
        for array in [self.obs,self.next,self.actions,self.rewards,self.dones]:array.fill(0)
    @property
    def nbytes(self):return sum(a.nbytes for a in [self.obs,self.next,self.actions,self.rewards,self.dones])
    def add(self,obs,next_obs,actions,rewards,dones):
        arrays=[np.asarray(a) for a in [obs,next_obs,actions,rewards,dones]];n=len(arrays[0])
        if n>self.capacity or any(len(a)!=n for a in arrays) or arrays[0].shape!=(n,self.dim) or arrays[1].shape!=(n,self.dim):
            raise ValueError('Invalid replay transition shapes')
        if not all(np.isfinite(a).all() for a in arrays[:4]):raise ValueError('Nonfinite replay input')
        if np.any((arrays[2]<0)|(arrays[2]>=16)|(arrays[2]!=arrays[2].astype(np.int64))):raise ValueError('Invalid discrete actions')
        first=min(n,self.capacity-self.position)
        for target,values in zip([self.obs,self.next,self.actions,self.rewards,self.dones],arrays):
            target[self.position:self.position+first]=values[:first]
            if first<n:target[:n-first]=values[first:]
        self.position=(self.position+n)%self.capacity;self.size=min(self.capacity,self.size+n)
    def sample(self,count,device):
        if self.size<1 or not 1<=count<=512:raise ValueError('Invalid replay sample')
        indices=self.rng.integers(0,self.size,count)
        return tuple(torch.as_tensor(a[indices],device=device) for a in [self.obs,self.next,self.actions,self.rewards,self.dones])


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


class SACAgent:
    def __init__(self,config,device):
        config.validate();self.config=config;self.device=torch.device(device)
        def network(gain=1.):return SACActor(config.hidden_size,config.observation_dim,config.action_dim,gain).to(self.device)
        self.actor=network(config.actor_output_gain);self.q1=network();self.q2=network();self.t1=network();self.t2=network()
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
