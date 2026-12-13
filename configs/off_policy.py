"""Existing SAC/Flash/TD3 defaults and validated bounds."""
from dataclasses import dataclass, asdict, field
import math
from envs.qwop.html.state import observation_dim

@dataclass(frozen=True)
class SACConfig:
    algorithm: str = 'sac'
    model: str | None = None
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
    observation_dim: int = field(default_factory=observation_dim)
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


@dataclass(frozen=True)
class FastConfig:
    algorithm: str = 'flashsac_discrete'
    model: str | None = None
    total_timesteps: int = 5_000_000
    num_envs: int = 128
    seed: int = 1
    observation_dim: int = field(default_factory=observation_dim)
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
        if self.action_dim!=16: raise ValueError('QWOP requires 16 key-mask actions')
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

