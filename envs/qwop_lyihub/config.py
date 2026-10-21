"""Pinned native physics with versioned native or explicitly selected tasks."""
from dataclasses import asdict,dataclass

@dataclass(frozen=True)
class LYiHubConfig:
    game:str='qwop-lyihub'
    game_mode:str='classic_100m'
    reward_profile:str='classic_100m'
    eval_episodes:int=1
    action_repeat:int=1
    frame_stack:int=1
    backend:str='upstream_dll_cpp'
    upstream_commit:str='a8b29747c03e297f115975f60b8ba11157a1634f'
    observation_schema:str='upstream_native_v1'
    policy_encoding:str='raw_v0'
    timeout_bootstrap:bool=False
    reward_mode:str='native'
    episode_limit_frames:int|None=None
    target_speed:float=3.0

    @classmethod
    def from_dict(cls,values):
        # Unversioned completed runs used the historical generic-PPO bootstrap.
        values=dict(values);values.setdefault('timeout_bootstrap',True)
        return cls(**values)

    @property
    def max_episode_steps(self):
        if self.episode_limit_frames is not None:return self.episode_limit_frames
        return 1350 if self.game_mode=='long_jump_30m' else 3600
    @property
    def eval_max_steps(self):return self.max_episode_steps
    @property
    def observation_dim(self):return 66 if self.game_mode=='hurdle_110m' else 68
    def validate(self):
        if self.game!='qwop-lyihub':raise ValueError('LYiHubConfig requires qwop-lyihub')
        if self.game_mode not in ('classic_100m','hurdle_110m','long_jump_30m') or self.reward_profile!=self.game_mode:
            raise ValueError('Use the matching unmodified upstream game mode and reward profile')
        if type(self.eval_episodes) is not int or self.eval_episodes<1:raise ValueError('eval_episodes must be positive')
        if type(self.timeout_bootstrap) is not bool:raise ValueError('timeout_bootstrap must be bool')
        import math
        if not math.isfinite(self.target_speed) or self.target_speed<=0:raise ValueError('target_speed must be finite and positive')
        if self.reward_mode=='native':
            if self.episode_limit_frames is not None or self.target_speed!=3.:raise ValueError('Native task does not accept custom reward/horizon settings')
        elif self.reward_mode in ('upright_speed_displacement_v1','upright_speed_displacement_linear_v1'):
            if self.game_mode!='classic_100m' or type(self.episode_limit_frames) is not int or self.episode_limit_frames<1 or self.timeout_bootstrap:
                raise ValueError('Displacement task requires classic physics, a finite frame limit and zero timeout bootstrap')
        else:raise ValueError('Unknown LYiHub reward mode')
        from .state import ENCODINGS
        if self.policy_encoding not in ENCODINGS:raise ValueError('Unknown LYiHub policy encoding')
        if (self.action_repeat,self.frame_stack,self.backend,self.upstream_commit,self.observation_schema)!=(1,1,'upstream_dll_cpp','a8b29747c03e297f115975f60b8ba11157a1634f','upstream_native_v1'):
            raise ValueError('Unsupported modification to the pinned upstream environment')
    def to_dict(self):return asdict(self)
